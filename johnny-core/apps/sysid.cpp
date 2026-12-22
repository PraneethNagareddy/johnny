// johnny-sysid: static hold + steps + chirp on one servo at a time, 200+ Hz, for johnny-rl's actuator fit (rl/fit_sysid.py).
//   johnny-sysid --mock --config config/robot_config.json --joints right-arm-elbow,right-arm-pitch --out sysid
//   johnny-sysid --port /dev/ttyACM0 --config ~/johnny-agent/robot_config.json --joints right-arm-elbow,right-arm-pitch
//                --confirm --out sysid        # robot on a stand, limbs free; pose the arm horizontal for the hold
//   johnny-sysid --mock --id 4 --out sysid    # by servo id, without a config (no joint name / pose in the JSON)
// The fitter needs >= 2 joints with different inertia / gravity load (one light joint is not identifiable).
// Per sample (one bus round trip each): write goal (42) then read 56..70 (position, speed, load, voltage, temp,
// status, moving, current); t_write_us / t_ack_us / t_read_us timestamp the write start, its status reply and the
// read reply (latency measured directly). Writes <out>_<joint>.csv and .csv.json (joint name, servo id, the full
// 18-joint start pose in MJCF rad, registers 0-1, 7, 9-13, 21-23, 33, 40, 41, 46, 48, the plan). Safety: offsets capped (steps 0.35 rad, chirp 0.15 rad / 12 Hz), the range must lie inside the servo's
// angle limits, abort -> back to the start position on status != 0, temperature >= 60 C, or |load| > 90 % for
// 0.5 s. The torque state is restored at the end. Do not run while johnny-agent / johnny-core owns the bus.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>

#include "bus/mock_sts.h"
#include "bus/sts_bus.h"
#include "core/args.h"
#include "core/clock.h"
#include "joints/joint_map.h"
#include "sysid/sysid_signal.h"

using namespace johnny;

namespace {
struct Target {
  std::uint8_t id = 0;
  std::string name;  ///< MJCF joint name ("" without --config)
  int index = -1;    ///< MJCF index
};

// one joint: returns "" on success, else the abort / error reason
std::string run_joint(sts::StsBus& bus, const Target& tg, const SysidPlan& plan, double hz, const std::string& out,
                      const RobotConfig* cfg, bool mock) {
  const std::uint8_t id = tg.id;
  if (!bus.ping(id)) return "servo " + std::to_string(id) + " does not answer";
  nlohmann::json regs;
  for (int r : {0, 1, 7, 9, 11, 13, 21, 22, 23, 33, 40, 41, 46, 48})
    regs[std::to_string(r)] = bus.read_reg(id, static_cast<std::uint8_t>(r));
  const int start = bus.read_reg(id, sts::kRegPresentPosition) % sts::kTicksPerRev;
  const double tpr = sts::kTicksPerRev / (2 * M_PI);  // ticks per rad
  const int span = static_cast<int>(std::ceil(plan.max_abs_offset() * tpr));
  const int lo = regs["9"], hi = regs["11"];
  if ((lo || hi) && (start - span < lo || start + span > hi))
    return "start " + std::to_string(start) + " +- " + std::to_string(span) + " ticks leaves the angle limits [" +
           std::to_string(lo) + ", " + std::to_string(hi) + "]: move the joint toward the middle first";
  if (regs["33"] != 0) return "servo is not in position mode (reg 33 = " + regs["33"].dump() + ")";
  // the full start pose (MJCF rad) so the fitter can rebuild the gravity load
  nlohmann::json pose = nlohmann::json::object();
  if (cfg)
    for (const JointConfig& jc : cfg->joints) {
      if (!jc.present || jc.disabled || jc.id < 0) continue;
      try {
        pose[jc.name] = jc.ticks_to_rad(bus.read_reg(static_cast<std::uint8_t>(jc.id), sts::kRegPresentPosition) % 4096);
      } catch (const std::exception&) {
        pose[jc.name] = nullptr;  // not answering
      }
    }
  const bool torque_was_on = regs["40"] == 1;
  auto write_goal = [&](int ticks) {
    std::uint8_t b[2] = {static_cast<std::uint8_t>(ticks & 0xff), static_cast<std::uint8_t>((ticks >> 8) & 0xff)};
    bus.write(id, sts::kRegGoalPosition, b);
  };
  write_goal(start);
  if (!torque_was_on) bus.write_reg(id, sts::kRegTorqueEnable, 1);

  std::FILE* f = std::fopen(out.c_str(), "w");
  if (!f) return "cannot write " + out;
  std::fprintf(f, "t_s,phase,segment,goal_ticks,pos_ticks,speed_tps,load_pct,voltage_v,temp_c,status,moving,current_a,"
                  "goal_rad,pos_rad,t_write_us,t_ack_us,t_read_us\n");
  const Nanos period = static_cast<Nanos>(1e9 / hz);
  const Nanos t0 = now_ns();
  const int n = static_cast<int>(std::ceil(plan.duration() * hz));
  std::string abort_why;
  double over_load_s = 0;
  int misses = 0, late = 0;
  for (int k = 0; k < n && abort_why.empty(); ++k) {
    const Nanos due = t0 + k * period;
    if (now_ns() > due + period) ++late;
    sleep_until_ns(due);
    const double t = ns_to_s(now_ns() - t0);
    const auto smp = plan.at(t);
    const int goal = start + static_cast<int>(std::lround(smp.offset * tpr));
    Nanos tw = 0, ta = 0, tr = 0;
    sts::Bytes r;
    try {
      tw = now_ns();
      write_goal(goal);
      ta = now_ns();
      r = bus.read(id, sts::kRegPresentPosition, 15);  // 56..70
      tr = now_ns();
    } catch (const std::exception&) {
      if (++misses > 10) abort_why = "servo stopped answering";
      continue;
    }
    if (r.size() < 15) {
      ++misses;
      continue;
    }
    auto u16 = [&](int off) { return static_cast<std::uint32_t>(r[off] | (r[off + 1] << 8)); };
    const int pos = sts::decode(u16(0), 15), spd = sts::decode(u16(2), 15), load = sts::decode(u16(4), 10);
    const double volt = r[6] / 10.0;
    const int temp = r[7], status = r[9], moving = r[10];
    const double cur = sts::decode(u16(13), 15) * 0.0065;
    std::fprintf(f, "%.5f,%s,%d,%d,%d,%d,%.1f,%.1f,%d,%d,%d,%.4f,%.6f,%.6f,%.1f,%.1f,%.1f\n", t, smp.phase, smp.segment,
                 goal, pos, spd, load / 10.0, volt, temp, status, moving, cur, smp.offset, (pos - start) / tpr,
                 ns_to_us(tw - t0), ns_to_us(ta - t0), ns_to_us(tr - t0));
    if (status != 0) abort_why = "servo status " + std::to_string(status);
    if (temp >= 60) abort_why = "temperature " + std::to_string(temp) + " C";
    over_load_s = std::abs(load) > 900 ? over_load_s + 1.0 / hz : 0;
    if (over_load_s >= 0.5) abort_why = "load > 90 % for 0.5 s (blocked?)";
  }
  std::fclose(f);
  write_goal(start);
  sleep_until_ns(now_ns() + 300'000'000);
  if (!torque_was_on) bus.write_reg(id, sts::kRegTorqueEnable, 0);

  nlohmann::json meta{{"format", "johnny-sysid/2"},
                      {"servo_id", id},
                      {"joint", tg.name.empty() ? nlohmann::json(nullptr) : nlohmann::json(tg.name)},
                      {"mjcf_index", tg.index},
                      {"hz", hz},
                      {"start_ticks", start},
                      {"ticks_per_rad", tpr},
                      {"sign", cfg && tg.index >= 0 ? cfg->joints[static_cast<std::size_t>(tg.index)].sign : 0},
                      {"start_pose_mjcf_rad", pose},
                      {"registers", regs},
                      {"plan", {{"steps", plan.steps}, {"hold_s", plan.hold_s}, {"settle_s", plan.settle_s},
                                {"static_s", plan.static_s}, {"static_offset", plan.static_offset},
                                {"chirp_amp", plan.chirp_amp}, {"chirp_f0", plan.chirp_f0},
                                {"chirp_f1", plan.chirp_f1}, {"chirp_s", plan.chirp_s}}},
                      {"convention", "goal_rad / pos_rad are relative to start_ticks, in SERVO direction: "
                                     "q_mjcf = start_pose_mjcf_rad[joint] + sign * rad"},
                      {"timestamps", "t_write_us = goal write sent, t_ack_us = its status reply, t_read_us = "
                                     "position read reply; all from the run start"},
                      {"mock", mock},
                      {"misses", misses},
                      {"late_samples", late},
                      {"aborted", abort_why}};
  std::ofstream(out + ".json") << meta.dump(2) << "\n";
  std::printf("sysid: %s %s (%d samples planned, %d misses, %d late)%s%s\n", out.c_str(),
              tg.name.empty() ? "" : tg.name.c_str(), n, misses, late, abort_why.empty() ? "" : "  ABORTED: ",
              abort_why.c_str());
  return abort_why;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    Args a(argc, argv, {"mock", "confirm", "help"});
    if (a.has("help") || (!a.has("id") && !a.has("joints"))) {
      std::puts("johnny-sysid (--mock | --port /dev/ttyACM0 --confirm) (--joints NAME[,NAME] --config robot_config.json\n"
                "             | --id N[,N]) [--out sysid] [--hz 200] [--steps 0.1,-0.1,0.3,-0.3,0.6,-0.6] [--hold 1.0]\n"
                "             [--settle 1.0] [--static-s 3] [--static-offset 0] [--chirp-amp 0.1] [--f0 0.2] [--f1 8]\n"
                "             [--chirp-s 10]");
      return a.has("help") ? 0 : 2;
    }
    SysidPlan plan;
    auto parse_list = [](const std::string& s) {
      std::vector<std::string> v;
      for (std::size_t p = 0; p <= s.size();) {
        auto e = s.find(',', p);
        if (e == std::string::npos) e = s.size();
        if (e > p) v.push_back(s.substr(p, e - p));
        p = e + 1;
      }
      return v;
    };
    if (a.has("steps")) {
      plan.steps.clear();
      for (auto& x : parse_list(a.str("steps"))) plan.steps.push_back(std::atof(x.c_str()));
    }
    plan.hold_s = a.num("hold", plan.hold_s);
    plan.settle_s = a.num("settle", plan.settle_s);
    plan.static_s = a.num("static-s", plan.static_s);
    plan.static_offset = a.num("static-offset", plan.static_offset);
    plan.chirp_amp = a.num("chirp-amp", plan.chirp_amp);
    plan.chirp_f0 = a.num("f0", plan.chirp_f0);
    plan.chirp_f1 = a.num("f1", plan.chirp_f1);
    plan.chirp_s = a.num("chirp-s", plan.chirp_s);
    for (auto& n : plan.sanitize()) std::fprintf(stderr, "sysid: %s\n", n.c_str());
    const double hz = std::clamp(a.num("hz", 200), 20.0, 500.0);
    const std::string out = a.str("out", "sysid");

    std::unique_ptr<RobotConfig> cfg;
    if (a.has("config")) cfg = std::make_unique<RobotConfig>(RobotConfig::load_file(a.str("config")));
    std::vector<Target> targets;
    if (a.has("joints")) {
      if (!cfg) throw std::runtime_error("--joints needs --config robot_config.json (the servo map)");
      for (auto& n : parse_list(a.str("joints"))) {
        const int idx = mjcf_index(n);
        if (idx < 0) throw std::runtime_error("unknown joint '" + n + "'");
        const JointConfig& jc = cfg->joints[static_cast<std::size_t>(idx)];
        if (!jc.present || jc.disabled || jc.id < 0) throw std::runtime_error("joint '" + n + "' has no servo in the config");
        targets.push_back({static_cast<std::uint8_t>(jc.id), n, idx});
      }
    } else {
      for (auto& x : parse_list(a.str("id"))) {
        Target t{static_cast<std::uint8_t>(std::atoi(x.c_str())), "", -1};
        if (cfg)
          for (const JointConfig& jc : cfg->joints)
            if (jc.id == t.id) t.name = jc.name, t.index = jc.index;
        targets.push_back(t);
      }
    }
    if (!a.has("mock") && !a.has("confirm"))
      throw std::runtime_error("this moves " + std::to_string(targets.size()) +
                               " servo(s) on the real robot: put Johnny on a stand with the limbs free, then add --confirm");

    std::unique_ptr<SerialPort> port;
    if (a.has("mock")) {
      std::set<std::uint8_t> ids;
      for (auto& t : targets) ids.insert(t.id);
      if (cfg)
        for (const JointConfig& jc : cfg->joints)
          if (jc.present && jc.id >= 0) ids.insert(static_cast<std::uint8_t>(jc.id));
      port = std::make_unique<sts::MockStsPort>(ids);
    } else {
      port = open_posix_serial(a.str("port", "/dev/ttyACM0"), static_cast<int>(a.num("baud", 1'000'000)));
    }
    sts::StsBus bus(*port);
    int failed = 0;
    for (auto& t : targets) {
      const std::string file = out + "_" + (t.name.empty() ? "id" + std::to_string(t.id) : t.name) + ".csv";
      const std::string why = run_joint(bus, t, plan, hz, file, cfg.get(), a.has("mock"));
      if (!why.empty()) {
        std::fprintf(stderr, "sysid: %s: %s\n", t.name.empty() ? std::to_string(t.id).c_str() : t.name.c_str(), why.c_str());
        ++failed;
      }
    }
    return failed ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "johnny-sysid: %s\n", e.what());
    return 1;
  }
}
