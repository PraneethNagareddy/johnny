// johnny-core: the on-robot control process.
//   Robot (Servo/Joint/Hand/Leg, Imu, VoltageSensor, BatteryManager, StateEstimator, TelemetryManager, AlertBus)
//   + ControlLoop (50 Hz: read -> estimate -> target source -> safety -> write) with Monitor / Hold sources.
// Policy skills (SkillManager) plug in at the target source once the interface is agreed.
//
//   johnny-core --mock                                       # Mac: mock bus + mock IMU/INA226
//   johnny-core --config ~/johnny-agent/robot_config.json    # Pi, monitor only (no writes, torque untouched)
//   johnny-core --config ... --hold --seconds 10             # Pi, hold pose (robot on a stand!)
//   johnny-core ... --log /tmp/run.csv                       # per-tick CSV (+ .alerts.csv)
//
//   johnny-core ... --studio 8765                            # Studio protocol (johnny-agent's) on WS :8765
//
// Do not run while johnny-agent (Studio) owns the bus: `sudo systemctl stop johnny-agent` first. With --studio,
// johnny-core replaces it (Studio connects to johnny-core on the same port).
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>

#include "control/control_loop.h"
#ifdef JOHNNY_HAVE_MUJOCO
#include "collision/self_collision.h"
#endif
#include "control/rt_config.h"
#include "core/args.h"
#include "robot/robot.h"
#include "skills/skill_manager.h"
#include <thread>
#include "goals/planner_server.h"
#include "net/studio_server.h"

using namespace johnny;

namespace {
std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

void usage() {
  std::puts(
      "johnny-core [--mock] [--config robot_config.json] [--hold] [--seconds N] [--hz 50]\n"
      "            [--disable ID]... [--chunk 9] [--no-sync-read] [--rt-cpu 3] [--rt-prio 80]\n"
      "            [--calib-s 2] [--report-s 1] [--log run.csv] [--no-fall-detect] [--rt-config config/rt_loop.json]\n"
      "            [--collision-model johnny_collision.xml]   (MuJoCo builds: enables safety.self_collision)\n"
      "            [--kinematics kinematics.json] (enables estimation.foot_contact)\n"
      "            [--skills config/skills.json] [--exports DIR] [--skill NAME [--vx --vy --yaw --depth --side]] [--no-chain]\n"
      "            [--planner PORT (8766; needs --skills)] [--planner-host 0.0.0.0] [--planner-token SECRET]\n"
      "            [--studio PORT (8765)] [--studio-host 0.0.0.0] [--studio-hz 20] [--studio-no-save]");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    Args args(argc, argv, {"mock", "hold", "no-sync-read", "no-fall-detect", "no-chain", "studio-no-save", "help"});
    if (args.has("help")) {
      usage();
      return 0;
    }
    const bool mock = args.has("mock");
    std::string cfg_path = args.str("config", mock ? JOHNNY_DEFAULT_CONFIG : "");
    if (cfg_path.empty()) {
      usage();
      std::fprintf(stderr, "--config is required on the robot\n");
      return 2;
    }
    RobotConfig cfg = RobotConfig::load_file(cfg_path);
    for (auto& s : args.all("disable"))
      for (int id : parse_id_list(s))
        for (auto& j : cfg.joints)
          if (j.present && j.id == id) j.disabled = true;
    for (auto& w : cfg.warnings) std::fprintf(stderr, "config: %s\n", w.c_str());
    for (auto& j : cfg.joints)
      if (j.disabled) std::fprintf(stderr, "config: joint %s (id %d) DISABLED\n", j.name.c_str(), j.id);

    RtLoopConfig rtc;
    if (args.has("rt-config")) rtc = RtLoopConfig::load_file(args.str("rt-config"));
    const double hz = args.num("hz", rtc.hz);
    Robot::Options ro;
    ro.dt = 1.0 / hz;
    ro.imu.hz = rtc.imu.rate_hz > 0 ? rtc.imu.rate_hz : ro.imu.hz;
    ro.battery.poll_hz = rtc.battery.rate_hz > 0 ? rtc.battery.rate_hz : ro.battery.poll_hz;
    ro.bus.sync_read_chunk = static_cast<int>(args.num("chunk", ro.bus.sync_read_chunk));
    ro.bus.use_sync_read = !args.has("no-sync-read");
    RobotHardware hw = mock ? RobotHardware::mock(cfg) : RobotHardware::real(cfg);
    if (!hw.power) std::fprintf(stderr, "WARNING: INA226 unavailable: no battery monitoring or cutoff\n");
    Robot robot(cfg, std::move(hw), ro);

    robot.telemetry().addSink(std::make_shared<ConsoleSink>(args.num("report-s", 1.0)));
    if (args.has("log")) robot.telemetry().addSink(std::make_shared<CsvLogSink>(args.str("log")));

    double calib = args.num("calib-s", 2.0);
    std::printf("calibrating gyro for %.1f s: keep Johnny still...\n", calib);
    robot.start(calib);
    Vec3 b = robot.gyro().bias();
    std::printf("gyro bias [%.4f %.4f %.4f] rad/s\n", b[0], b[1], b[2]);

    SafetyConfig sc;
    sc.fall_detection = !args.has("no-fall-detect");
    ControlLoop::Options lo;
    lo.hz = hz;
    lo.rt_priority = static_cast<int>(args.num("rt-prio", 80));
    lo.cpu = static_cast<int>(args.num("rt-cpu", 3));
    std::unique_ptr<SkillManager> skills;
    if (args.has("skills")) {
      skills = std::make_unique<SkillManager>(robot);
      for (auto& w : skills->load_config(args.str("skills"), args.str("exports", JOHNNY_RL_EXPORTS_DEFAULT)))
        std::fprintf(stderr, "skills: %s\n", w.c_str());
      std::string list;
      for (auto& n : skills->names()) list += " " + n;
      std::printf("skills:%s\n", list.c_str());
      if (args.has("no-chain")) skills->allow_chains = false;
      if (!skills->allow_chains) std::printf("skills: transition chains OFF (a skill runs only if its posture holds now)\n");
    }
    ControlLoop loop(robot, sc, lo);
    if (args.has("kinematics")) {
      loop.setKinematics(std::make_shared<Kinematics>(Kinematics::load(args.str("kinematics"))));
      std::printf("kinematics: %s\n", args.str("kinematics").c_str());
    }
    if (skills) {
      loop.setSkillSource(skills.get());
      skills->set_estop([&loop] { loop.post({Command::Kind::EStop}); });
    }
#ifdef JOHNNY_HAVE_MUJOCO
    if (args.has("collision-model")) {
      loop.setCollisionChecker(std::shared_ptr<SelfCollisionChecker>(SelfCollisionChecker::load(args.str("collision-model"))));
      std::printf("self-collision: %s\n", args.str("collision-model").c_str());
    }
#endif
    for (auto& w : loop.configure(rtc)) std::fprintf(stderr, "%s\n", w.c_str());
    std::printf("RT loop: %zu stages, %zu enabled, budget %.1f ms\n", loop.pipeline().leaf_count(),
                loop.pipeline().enabled_leaf_count(), 1000.0 / hz);
    if (args.has("hold")) loop.post({Command::Kind::Hold});
    if (args.has("skill")) {
      if (!skills) throw std::runtime_error("--skill needs --skills config/skills.json");
      loop.post(Command::make_skill(args.str("skill").c_str(), args.num("vx", 0), args.num("vy", 0), args.num("yaw", 0),
                                    args.num("depth", 0), static_cast<int>(args.num("side", 0))));
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::unique_ptr<GoalManager> goals;
    std::unique_ptr<PlannerServer> planner;
    if (args.has("planner")) {
      if (!skills) throw std::runtime_error("--planner needs --skills config/skills.json");
      goals = std::make_unique<GoalManager>(
          GoalConfig{}, GoalManager::skills_of(*skills), [&loop](const Command& c) { loop.post(c); },
          [&skills] { return skills->status(); }, [&robot] { return robot.state().latest(); });
      PlannerServer::StateJson state_json = [&robot, &skills] {
        JohnnyState s = robot.state().latest();
        auto b = robot.battery().status();
        return nlohmann::json{{"posture", std::string(to_string(s.posture))}, {"battery_v", b.voltage},
                              {"battery_low", b.low}, {"battery_critical", b.critical}, {"faulty_joints", s.faulty_joints}, {"safety_flags", s.safety_flags},
                              {"odom", s.odom_valid ? nlohmann::json{{"fwd", s.odom_fwd}, {"lat", s.odom_lat},
                                                                    {"x", s.odom_x}, {"y", s.odom_y}}
                                                    : nlohmann::json(nullptr)},
                              {"skill", skills->status().active[0] ? std::string(skills->status().active.data())
                                                                   : std::string(s.skill())}};
      };
      planner = std::make_unique<PlannerServer>(*goals, args.str("planner-host", "0.0.0.0"),
                                                static_cast<int>(args.num("planner", 8766)), state_json, skills->names());
      planner->set_loop_stats([&loop] { return loop.pipeline().stats().to_json(); });
      // shared secret for the LAN endpoint: --planner-token or JOHNNY_PLANNER_TOKEN (recommended off the Mac)
      std::string token = args.str("planner-token", std::getenv("JOHNNY_PLANNER_TOKEN") ? std::getenv("JOHNNY_PLANNER_TOKEN") : "");
      if (!token.empty()) planner->set_token(token);
      else if (args.str("planner-host", "0.0.0.0") != "127.0.0.1")
        std::fprintf(stderr, "planner: WARNING no token: anyone on the network can send goals (--planner-token)\n");
      std::string err;
      if (!planner->start(&err)) throw std::runtime_error("planner: " + err);
      std::printf("planner: ws://%s:%d\n", args.str("planner-host", "0.0.0.0").c_str(), planner->port());
    }
    std::unique_ptr<StudioServer> studio;
    if (args.has("studio")) {
      StudioOptions so;
      so.host = args.str("studio-host", "0.0.0.0");
      so.port = static_cast<int>(args.num("studio", 8765));
      so.telemetry_hz = args.num("studio-hz", 20);
      so.config_path = cfg_path;
      so.mock = mock;
      // the mock's default config is the test fixture: keep Studio's edits in memory
      so.save_config = !args.has("studio-no-save") && !(mock && !args.has("config"));
      studio = std::make_unique<StudioServer>(robot, loop, skills.get(), so);
      std::string err;
      if (!studio->start(&err)) throw std::runtime_error("studio: " + err);
      std::printf("studio: ws://%s:%d (%s, config %s%s)\n", so.host.c_str(), studio->port(), mock ? "MOCK" : "robot",
                  cfg_path.c_str(), so.save_config ? "" : ", edits not saved");
    }
    // --mock world: the mock IMU turns at the commanded yaw rate (so closed-loop turns work on the Mac)
    std::atomic<bool> world_stop{false};
    std::thread world;
    if (skills && robot.hardware().mock_imu) {
      world = std::thread([&] {
        while (!world_stop) {
          robot.hardware().mock_imu->yaw_rate = skills->status().cmd[2];
          sleep_until_ns(now_ns() + 20'000'000);
        }
      });
    }
    loop.run(g_stop, args.num("seconds", 0));
    world_stop = true;
    if (world.joinable()) world.join();
    if (planner) planner->stop();
    if (studio) studio->stop();

    bool any_torque = false;
    for (auto* j : robot.joints()) any_torque |= j->servo().torqueEnabled();
    if (any_torque) {
      robot.jointBus().setTorque(false);
      std::printf("exit: torque OFF\n");
    }
    robot.stop();
    if (skills) std::printf("skills: active %s, last request %s\n", skills->active().c_str(), skills->last_result().str().c_str());
    std::printf("%s", loop.loop_stats().c_str());
    const auto& bs = robot.bus().stats();
    const auto& r = loop.rate();
    std::printf("loop: %llu ticks, overruns %llu, period %s\n", static_cast<unsigned long long>(r.ticks()),
                static_cast<unsigned long long>(r.overruns()), r.period_hist().summary().c_str());
    std::printf("bus: requests %llu timeouts %llu missing replies %llu servo errors %llu\n",
                static_cast<unsigned long long>(bs.requests), static_cast<unsigned long long>(bs.timeouts),
                static_cast<unsigned long long>(bs.missing_replies), static_cast<unsigned long long>(bs.servo_errors));
    std::printf("telemetry dropped %zu, alerts dropped %zu\n", robot.telemetry().dropped(), robot.alerts().dropped());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "johnny-core: %s\n", e.what());
    return 1;
  }
}
