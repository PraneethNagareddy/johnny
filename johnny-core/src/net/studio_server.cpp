#include "net/studio_server.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <optional>
#include <set>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "skills/skill_manager.h"

namespace johnny {
using nlohmann::json;

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kTicksPerRad = 4096.0 / (2 * kPi);
double rad(double deg) { return deg * kPi / 180.0; }
double deg(double r) { return r * 180.0 / kPi; }
double round_to(double v, int digits) {
  const double f = std::pow(10.0, digits);
  return std::round(v * f) / f;
}
double wall_s() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}
// johnny-agent sts.rad_to_ticks / ticks_to_rad (no clamping)
int rad_to_ticks(double q, double zero, int sign) { return static_cast<int>(std::lround(zero + sign * q * kTicksPerRad)); }
double ticks_to_rad(double ticks, double zero, int sign) { return sign * (ticks - zero) / kTicksPerRad; }
double minjerk(double u) {
  u = std::clamp(u, 0.0, 1.0);
  return u * u * u * (10 - 15 * u + 6 * u * u);
}

/// Bus service window (RAII): the loop is paused while this lives.
class BusLease {
 public:
  BusLease(ControlLoop& l, int timeout_ms) : l_(l) {
    std::string why;
    if (!l_.acquire_bus(timeout_ms, &why)) throw std::runtime_error("bus not available: " + why);
  }
  ~BusLease() { l_.release_bus(flags); }
  void check_abort() const {
    if (l_.service_abort()) throw std::runtime_error("aborted: emergency stop");
  }
  unsigned flags = 0;

 private:
  ControlLoop& l_;
};

const char* skill_status_name(std::uint8_t s) {
  switch (static_cast<SkillManager::Status>(s)) {
    case SkillManager::Status::Accepted: return "accepted";
    case SkillManager::Status::Rejected: return "rejected";
    case SkillManager::Status::Queued: return "queued";
  }
  return "?";
}

json rpy_deg(const Quat& q, double yaw_off) {
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  const double r = std::atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
  const double p = std::asin(std::clamp(2 * (w * y - z * x), -1.0, 1.0));
  double yw = deg(std::atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))) - yaw_off;
  while (yw > 180) yw -= 360;
  while (yw < -180) yw += 360;
  return json::array({round_to(deg(r), 3), round_to(deg(p), 3), round_to(yw, 3)});
}
}  // namespace

json system_stats() {
  static const auto t0 = std::chrono::steady_clock::now();
  json out;
  out["uptime_s"] = std::lround(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  if (std::ifstream f("/sys/class/thermal/thermal_zone0/temp"); f) {
    long v = 0;
    if (f >> v) out["cpu_temp_c"] = round_to(v / 1000.0, 1);
  }
  if (std::ifstream f("/proc/net/wireless"); f) {
    std::string line;
    for (int n = 0; std::getline(f, line); ++n) {
      if (n < 2) continue;
      std::istringstream ss(line);
      std::string iface, status, link, level;
      if (ss >> iface >> status >> link >> level) {
        if (!iface.empty() && iface.back() == ':') iface.pop_back();
        if (!level.empty() && level.back() == '.') level.pop_back();
        out["wifi_iface"] = iface;
        out["wifi_dbm"] = std::atof(level.c_str());
      }
      break;
    }
  }
  double load[1];
  if (getloadavg(load, 1) == 1) out["load1"] = round_to(load[0], 2);
  return out;
}

StudioServer::StudioServer(Robot& robot, ControlLoop& loop, SkillManager* skills, StudioOptions opt)
    : robot_(robot), loop_(loop), skills_(skills), opt_(std::move(opt)) {
  if (!opt_.config_path.empty()) {
    std::ifstream f(opt_.config_path);
    if (!f) throw std::runtime_error("studio: cannot read " + opt_.config_path);
    cfg_ = json::parse(f);
  }
  if (cfg_.contains("safety")) opt_.lead_in_speed = cfg_["safety"].value("lead_in_speed", opt_.lead_in_speed);
  gest_state_ = nullptr;
}

StudioServer::~StudioServer() { stop(); }

bool StudioServer::start(std::string* err) {
  WsServer::Handlers h;
  h.on_open = [this](WsServer::ClientId c) { ws_->send(c, encode(hello())); };
  h.on_text = [this](WsServer::ClientId c, const std::string& t) { on_text(c, t); };
  h.on_idle = [this] {
    if (ws_->clients() == 0) return;
    const Nanos now = now_ns();
    if (now < next_tel_) return;
    const Nanos period = static_cast<Nanos>(1e9 / std::max(1.0, opt_.telemetry_hz));
    next_tel_ = (next_tel_ == 0 || now - next_tel_ > period) ? now + period : next_tel_ + period;
    ws_->broadcast(encode(telemetry()));
  };
  ws_ = std::make_unique<WsServer>(opt_.host, opt_.port, h, 10, 8u << 20);
  running_ = true;
  worker_ = std::thread([this] { worker(); });
  alerts_sub_ = robot_.alerts().subscribe_all([this](const Alert& a) { on_alert(a); });
  if (!ws_->start(err)) {
    stop();
    return false;
  }
  return true;
}

void StudioServer::stop() {
  stop_gesture();
  alerts_sub_.reset();
  if (running_.exchange(false)) {
    q_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }
  if (ws_) ws_->stop();
}

std::string StudioServer::encode(const json& m) {
  auto it = m.find("type");
  if (!m.is_object() || it == m.end()) return m.dump(-1, ' ', false, json::error_handler_t::replace);
  json rest = m;
  rest.erase("type");
  const std::string head = "{\"type\": " + it->dump();
  if (rest.empty()) return head + "}";
  const std::string r = rest.dump(-1, ' ', false, json::error_handler_t::replace);
  return head + ", " + r.substr(1);
}

// ------------------------------------------------------------------ transport
void StudioServer::on_text(WsServer::ClientId c, const std::string& text) {
  json msg;
  try {
    msg = json::parse(text);
  } catch (const std::exception&) {
    return;  // like the agent: not JSON, ignored
  }
  if (!msg.is_object()) return;
  const std::string cmd = msg.value("cmd", "");
  if (cmd == "hello") {
    ws_->send(c, encode(hello()));
    return;
  }
  // bus / config tools and waits run on the worker; everything that only posts commands runs here at once
  static const std::set<std::string> slow{"set_position", "read_reg", "read_all_regs", "write_reg", "set_zero",
                                          "update_joint", "scan",         "wiggle",   "power",   "skill"};
  if (slow.count(cmd)) {
    std::lock_guard lk(q_mu_);
    queue_.emplace_back(c, std::move(msg));
    q_cv_.notify_one();
    return;
  }
  const json rid = msg.contains("rid") ? msg["rid"] : json(nullptr);
  try {
    json res = handle(msg);
    ws_->send(c, encode({{"type", "reply"}, {"rid", rid}, {"ok", true}, {"result", res}}));
  } catch (const std::exception& e) {
    ws_->send(c, encode({{"type", "reply"}, {"rid", rid}, {"ok", false}, {"error", e.what()}}));
  }
}

void StudioServer::worker() {
  for (;;) {
    std::pair<WsServer::ClientId, json> job;
    {
      std::unique_lock lk(q_mu_);
      q_cv_.wait(lk, [this] { return !running_ || !queue_.empty(); });
      if (!running_) return;
      job = std::move(queue_.front());
      queue_.pop_front();
    }
    const json rid = job.second.contains("rid") ? job.second["rid"] : json(nullptr);
    json out;
    try {
      out = {{"type", "reply"}, {"rid", rid}, {"ok", true}, {"result", handle(job.second)}};
    } catch (const std::exception& e) {
      out = {{"type", "reply"}, {"rid", rid}, {"ok", false}, {"error", e.what()}};
    }
    if (ws_) ws_->send(job.first, encode(out));
  }
}

void StudioServer::emit(const json& ev) {
  if (ws_) ws_->broadcast(encode(ev));
}

void StudioServer::on_alert(const Alert& a) {
  const std::string jn = a.joint >= 0 && a.joint < kNumJoints ? std::string(kMjcfJointNames[a.joint]) : "";
  emit({{"type", "event"},
        {"event", "alert"},
        {"alert",
         {{"type", std::string(to_string(a.type))},
          {"severity", std::string(to_string(a.severity))},
          {"source", std::string(a.source_sv())},
          {"text", std::string(a.text_sv())},
          {"joint", jn.empty() ? json(nullptr) : json(jn)},
          {"servo_id", a.servo_id},
          {"value", a.value},
          {"t", wall_s()}}}});
  if (a.type == AlertType::ServoOverheat && a.servo_id >= 0)  // the agent's toast
    emit({{"type", "event"}, {"event", "overtemp"}, {"id", a.servo_id}, {"joint", jn}, {"temp", a.value},
          {"limit", robot_.state().params().warn_temp_c}});
}

// ------------------------------------------------------------------ hello / telemetry
json StudioServer::hello() const {
  json regs = json::object();
  for (const auto& r : sts::all_registers())
    regs[std::to_string(r.addr)] = {{"name", std::string(r.name)}, {"size", r.size}, {"access", r.writable ? "RW" : "R"},
                                    {"area", r.eeprom ? "EEPROM" : "SRAM"}, {"signed", r.sign_bit >= 0}, {"desc", ""}};
  char host[256] = {};
  gethostname(host, sizeof host - 1);
  json h = {{"type", "hello"},
            {"agent", "johnny-agent"},  // Studio's discovery looks for this name
            {"impl", "johnny-core"},
            {"version", 2},
            {"mock", opt_.mock},
            {"host", host},
            {"registers", regs},
            {"status_bits", {{"0", "voltage"}, {"1", "angle sensor"}, {"2", "overheat"}, {"3", "overcurrent"}, {"5", "overload"}}},
            {"skills", skills_ ? json(skills_->names()) : json::array()},
            {"v2", {"skill", "skill_stop", "velocity", "estop", "clear_faults", "zero_heading", "loop_stats",
                    "skill_status", "list_skills"}}};
  std::lock_guard lk(cfg_mu_);
  h["config"] = cfg_;
  return h;
}

json StudioServer::telemetry() {
  const JohnnyState s = robot_.state().latest();
  json servos = json::array();
  double shunt = 0.002;
  {
    std::lock_guard lk(cfg_mu_);
    if (cfg_.contains("ina226")) shunt = cfg_["ina226"].value("shunt_ohm", shunt);
    for (const auto& jj : cfg_.value("joints", json::array())) {
      const std::string name = jj.value("name", "");
      const int id = jj.value("id", -1);
      const int j = mjcf_index(name);
      json sv = {{"id", id}, {"joint", name}};
      if (j < 0) {
        sv["ok"] = false;
        sv["error"] = "not an MJCF joint";
      } else if (!s.enabled[j]) {
        sv["ok"] = false;
        sv["error"] = "disabled";
      } else if (!s.online[j]) {
        sv["ok"] = false;
        sv["error"] = "not responding";
      } else {
        sv["ok"] = true;
        sv["ticks"] = s.ticks[j];
        sv["q"] = round_to(s.q[j], 4);
        sv["speed"] = round_to(s.dq[j], 3);
        sv["load"] = round_to(s.load[j] * 100.0, 1);  // % of max torque, MJCF direction
        sv["voltage"] = round_to(s.servo_v[j], 1);
        sv["temp"] = s.temp_c[j];
        sv["status"] = s.servo_status[j];
        sv["moving"] = (s.moving_joints >> j) & 1u;
        sv["current_ma"] = round_to(s.servo_a[j] * 1000.0, 1);
        sv["torque"] = s.torque[j] ? 1 : 0;
        sv["goal_ticks"] = s.goal_ticks[j];
        sv["q_goal"] = round_to(s.target[j], 4);
        sv["slow_errors"] = s.slow_errors[j];
      }
      servos.push_back(std::move(sv));
    }
  }
  const Nanos now = now_ns();
  json power;
  if (s.battery.ok) {
    if (last_tel_) energy_wh_ += s.battery.voltage * s.battery.current * ns_to_s(now - last_tel_) / 3600.0;
    power = {{"ok", true},
             {"bus_v", round_to(s.battery.voltage, 3)},
             {"current_a", round_to(s.battery.current, 3)},
             {"power_w", round_to(s.battery.voltage * s.battery.current, 2)},
             {"shunt_mv", round_to(s.battery.current * shunt * 1000.0, 3)},
             {"energy_wh", round_to(energy_wh_, 4)},
             {"level_pct", round_to(s.battery.level, 1)}};
  } else {
    power = {{"ok", false}, {"error", "no INA226 reading"}};
  }
  last_tel_ = now;
  json imu;
  if (s.imu.ok) {
    const auto& q = s.imu.quat;
    imu = {{"ok", true},
           {"chip", "ICM-45686"},
           {"quat", {q[0], q[1], q[2], q[3]}},
           {"rpy_deg", rpy_deg(q, yaw_offset_deg_.load())},
           {"gyro", {s.imu.gyro_b[0], s.imu.gyro_b[1], s.imu.gyro_b[2]}},
           {"accel", {s.imu.accel_b[0], s.imu.accel_b[1], s.imu.accel_b[2]}},
           {"gravity_b", {s.imu.gravity_b[0], s.imu.gravity_b[1], s.imu.gravity_b[2]}},
           {"temp_c", round_to(s.imu.temp_c, 1)}};
  } else {
    imu = {{"ok", false}, {"error", "IMU not ready"}};
  }
  json gesture;
  {
    std::lock_guard lk(gest_mu_);
    gesture = gest_state_;
  }
  std::string bus_name = "main";
  if (!robot_.config().buses.empty()) bus_name = robot_.config().buses.front().name;
  json core = {{"source", std::string(s.skill())},
               {"posture", std::string(to_string(s.posture))},
               {"motion", std::string(to_string(s.motion))},
               {"health", std::string(to_string(s.health))},
               {"tilt_deg", round_to(s.tilt_deg, 2)},
               {"safety_flags", s.safety_flags},
               {"flags", flags_to_string(s.safety_flags)},
               {"battery_pct", round_to(s.battery.level, 1)},
               {"faulty_joints", s.faulty_joints},
               {"hot_joints", s.hot_joints},
               {"self_collision_pairs", s.self_collision_pairs},
               {"studio_blocked", motion_block_reason()},
               {"loop", {{"tick", s.tick}, {"period_us", s.period_us}, {"read_us", s.read_us},
                         {"compute_us", s.compute_us}, {"write_us", s.write_us}, {"slow_us", s.slow_us},
                         {"overruns", s.overruns}, {"paused_ticks", loop_.paused_ticks()}}}};
  if (s.odom_valid) core["odom"] = {{"fwd", s.odom_fwd}, {"lat", s.odom_lat}, {"x", s.odom_x}, {"y", s.odom_y}};
  if (skills_) {
    const SkillStatus st = skills_->status();
    core["skill"] = {{"active", st.active.data()}, {"main", st.main.data()}, {"settled", st.main_settled},
                     {"busy", st.busy}, {"cmd", {st.cmd[0], st.cmd[1], st.cmd[2]}},
                     {"last", st.last_text.data()}};
  }
  return {{"type", "telemetry"}, {"t", wall_s()},     {"servos", servos},
          {"power", power},      {"imu", imu},        {"gesture", gesture},
          {"bus_errors", {{bus_name, s.bus_errors}}}, {"system", system_stats()},
          {"core", core}};
}

// ------------------------------------------------------------------ authority
std::string StudioServer::motion_block_reason() const {
  const JohnnyState s = robot_.state().latest();
  if (s.safety_flags & (kFlagTorqueOff | kFlagEStop))
    return "torque off is latched (" + flags_to_string(s.safety_flags & (kFlagTorqueOff | kFlagEStop | kFlagFallen |
                                                                          kFlagBatteryCutoff)) +
           "): send clear_faults first";
  const std::string src(s.skill());
  if (src == "monitor" || src == "operator") return "";
  if (skills_) {
    const SkillStatus st = skills_->status();
    const std::string a = st.active.data();
    if (st.busy) return "a skill plan is pending (" + a + "): stop it first";
    if (!a.empty() && a != "idle" && a != "hold" && a != "relax") return a + " is active: stop it first (stop)";
    return "";
  }
  return src == "hold" ? "" : src + " is active: stop it first (stop)";
}

// ------------------------------------------------------------------ dispatch
json StudioServer::handle(const json& msg) {
  const std::string cmd = msg.value("cmd", "");
  if (cmd == "ping") return {{"pong", wall_s()}, {"mock", opt_.mock}};
  if (cmd == "get_config") {
    std::lock_guard lk(cfg_mu_);
    return cfg_;
  }
  if (cmd == "torque") return torque(msg);
  if (cmd == "set_joints") return set_joints(msg);
  if (cmd == "set_position") return set_position(msg);
  if (cmd == "stop") return stop_cmd();
  if (cmd == "read_reg") {
    BusLease lease(loop_, opt_.lease_timeout_ms);
    const int id = msg.at("id").get<int>(), addr = msg.at("addr").get<int>();
    return {{"addr", addr}, {"value", robot_.bus().read_reg(static_cast<std::uint8_t>(id), static_cast<std::uint8_t>(addr))}};
  }
  if (cmd == "read_all_regs") return read_all_regs(msg.at("id").get<int>());
  if (cmd == "write_reg") {
    const int id = msg.at("id").get<int>(), addr = msg.at("addr").get<int>(), value = msg.at("value").get<int>();
    if (const std::string why = motion_block_reason(); !why.empty() && (addr == 40 || addr == 42))
      throw std::runtime_error("refused: " + why);
    BusLease lease(loop_, opt_.lease_timeout_ms);
    robot_.bus().write_reg(static_cast<std::uint8_t>(id), static_cast<std::uint8_t>(addr), value);
    if (addr == sts::kRegTorqueEnable)
      if (Joint* jt = robot_.jointById(id)) jt->servo().noteTorque(value == 1);
    if (addr == sts::kRegTorqueEnable || addr == sts::kRegGoalPosition) lease.flags |= ControlLoop::kLeaseMoved;
    return {{"written", true}};
  }
  if (cmd == "set_zero") return set_zero(msg.at("id").get<int>(), msg.value("method", "servo"));
  if (cmd == "update_joint") return update_joint(msg.at("name").get<std::string>(), msg.value("fields", json::object()));
  if (cmd == "play_gesture") return play_gesture(msg.at("gesture"));
  if (cmd == "go_pose") return go_pose(msg.at("pose").get<std::string>());
  if (cmd == "scan") return scan();
  if (cmd == "wiggle") return wiggle(msg.at("id").get<int>());
  if (cmd == "power") return power(msg.value("action", ""));
  // ---- v2
  if (cmd == "estop") {
    gest_cancel_ = true;
    loop_.post({Command::Kind::EStop});
    return {{"estop", true}};
  }
  if (cmd == "clear_faults") {
    loop_.post({Command::Kind::ClearFaults});
    return {{"cleared", true}};
  }
  if (cmd == "skill") return skill(msg);
  if (cmd == "skill_stop") {
    loop_.post({Command::Kind::SkillStop});
    return {{"stopping", true}};
  }
  if (cmd == "velocity") {
    Command c{Command::Kind::Velocity};
    c.vx = msg.value("vx", 0.0);
    c.vy = msg.value("vy", 0.0);
    c.yaw = msg.value("yaw", 0.0);
    loop_.post(c);
    return {{"vx", c.vx}, {"vy", c.vy}, {"yaw", c.yaw}};
  }
  if (cmd == "zero_heading") {
    const JohnnyState s = robot_.state().latest();
    const double cur = rpy_deg(s.imu.quat, 0)[2].get<double>();
    yaw_offset_deg_ = cur;
    return {{"yaw_offset_deg", cur}, {"note", "display offset for Studio's yaw; the policies' heading is not changed"}};
  }
  if (cmd == "loop_stats") return loop_.pipeline().stats().to_json();
  if (cmd == "skill_status") {
    if (!skills_) throw std::runtime_error("no skill layer (start johnny-core with --skills)");
    const SkillStatus st = skills_->status();
    return {{"active", st.active.data()}, {"main", st.main.data()}, {"settled", st.main_settled}, {"busy", st.busy},
            {"last_status", skill_status_name(st.last_status)}, {"last", st.last_text.data()},
            {"finished", st.finished.data()}, {"finished_ok", st.finished_ok}, {"finished_reason", st.finished_reason.data()}};
  }
  if (cmd == "list_skills") return skills_ ? json(skills_->names()) : json::array();
  throw std::invalid_argument("unknown cmd '" + cmd + "'");
}

// ------------------------------------------------------------------ motion
int StudioServer::index_of_id(int id) const {
  const JointConfig* jc = robot_.config().by_id(id);
  return jc ? jc->index : -1;
}

std::uint32_t StudioServer::mask_of_ids(const json& ids, json* used) const {
  std::uint32_t m = 0;
  if (ids.is_string() && ids.get<std::string>() == "all") {
    for (int j = 0; j < kNumJoints; ++j)
      if (robot_.config().joints[j].present) {
        m |= 1u << j;
        if (used) used->push_back(robot_.config().joints[j].id);
      }
    return m;
  }
  for (const auto& v : ids) {
    const int j = index_of_id(v.get<int>());
    if (j >= 0) m |= 1u << j;
    if (used) used->push_back(v.get<int>());
  }
  return m;
}

json StudioServer::torque(const json& msg) {
  const bool on = msg.at("on").get<bool>();
  const json ids = msg.value("ids", json("all"));
  json used = json::array();
  const std::uint32_t mask = mask_of_ids(ids, &used);
  const bool all = ids.is_string();
  if (!on) {  // always wins
    if (all) {
      stop_gesture();
      loop_.post({Command::Kind::TorqueOff});
    } else {
      Command c{Command::Kind::OperatorTorque};
      c.mask = mask;
      c.torque_on = false;
      loop_.post(c);
    }
    return {{"ids", used}, {"on", false}};
  }
  if (const std::string why = motion_block_reason(); !why.empty()) throw std::runtime_error("refused: " + why);
  Command c{Command::Kind::OperatorTorque};
  c.mask = mask;
  c.torque_on = true;
  loop_.post(c);
  return {{"ids", used}, {"on", true}};
}

json StudioServer::set_joints(const json& msg) {
  if (const std::string why = motion_block_reason(); !why.empty()) throw std::runtime_error("refused: " + why);
  Command c{Command::Kind::OperatorJoints};
  c.torque_on = msg.value("torque_on", true);
  int n = 0;
  for (auto& [name, v] : msg.at("q").items()) {
    const int j = mjcf_index(name);
    if (j < 0 || !robot_.config().joints[j].present) continue;
    c.q[j] = v.get<double>();
    c.mask |= 1u << j;
    ++n;
  }
  loop_.post(c);
  return {{"n", n}};
}

json StudioServer::set_position(const json& msg) {
  const int id = msg.at("id").get<int>();
  const int j = index_of_id(id);
  const bool torque_on = msg.value("enable_torque", true);
  if (const std::string why = motion_block_reason(); !why.empty()) throw std::runtime_error("refused: " + why);
  if (j < 0) {  // a servo not in robot_config.json: raw ticks, straight to the bus in the service window
    if (!msg.contains("ticks") || msg["ticks"].is_null())
      throw std::invalid_argument("rad/deg need the servo in robot_config.json; send raw 'ticks' instead");
    const int ticks = std::clamp(msg["ticks"].get<int>(), 0, 4095);
    BusLease lease(loop_, opt_.lease_timeout_ms);
    const std::uint32_t g = sts::encode(ticks, 15);
    const int sp = msg.value("speed", 0);
    const std::uint8_t data[7] = {static_cast<std::uint8_t>(msg.value("acc", 0)), static_cast<std::uint8_t>(g & 0xFF),
                                  static_cast<std::uint8_t>(g >> 8), 0, 0, static_cast<std::uint8_t>(sp & 0xFF),
                                  static_cast<std::uint8_t>(sp >> 8)};
    robot_.bus().write(static_cast<std::uint8_t>(id), sts::kRegAcceleration, data);
    if (torque_on) {
      const std::uint8_t one = 1;
      robot_.bus().write(static_cast<std::uint8_t>(id), sts::kRegTorqueEnable, std::span(&one, 1));
    }
    lease.flags |= ControlLoop::kLeaseMoved;
    return {{"id", id}, {"goal_ticks", ticks}};
  }
  const JointConfig jc = robot_.config().joints[j];
  double q;
  if (msg.contains("ticks") && !msg["ticks"].is_null())
    q = jc.ticks_to_rad(msg["ticks"].get<double>());
  else if (msg.contains("deg") && !msg["deg"].is_null())
    q = rad(msg["deg"].get<double>());
  else
    q = msg.at("rad").get<double>();
  Command c{Command::Kind::OperatorJoints};
  c.mask = 1u << j;
  c.q[j] = q;
  c.torque_on = torque_on;
  loop_.post(c);
  // speed / acc are not used: the loop writes acc = speed = 0 and its safety rate limit (4 rad/s) shapes motion
  return {{"id", id}, {"goal_ticks", jc.rad_to_ticks(q)}};
}

json StudioServer::stop_cmd() {
  const bool had = gest_running_.load();
  stop_gesture();
  const JohnnyState s = robot_.state().latest();
  const std::string why = motion_block_reason();
  if (!why.empty() && !(s.safety_flags & (kFlagTorqueOff | kFlagEStop))) {
    loop_.post({Command::Kind::SkillStop});  // walk: zero velocity and stand; others: hold
    return {{"stopped", std::string(s.skill())}, {"gesture", had}};
  }
  loop_.post({Command::Kind::OperatorHold});
  int held = 0;
  for (int j = 0; j < kNumJoints; ++j) held += s.online[j] && s.torque[j];
  return {{"held", held}, {"gesture", had}};
}

// ------------------------------------------------------------------ bus tools (service window)
json StudioServer::read_all_regs(int id) {
  BusLease lease(loop_, opt_.lease_timeout_ms);
  const auto u8 = static_cast<std::uint8_t>(id);
  sts::Bytes raw = robot_.bus().read(u8, 0, 40);
  sts::Bytes b = robot_.bus().read(u8, 40, 31);
  raw.insert(raw.end(), b.begin(), b.end());  // EEPROM block, then SRAM block (71 bytes)
  json out = json::object();
  for (const auto& r : sts::all_registers()) {
    if (r.addr + r.size > raw.size()) continue;
    std::uint32_t v = r.size == 2 ? sts::get_u16(raw.data() + r.addr) : raw[r.addr];
    out[std::to_string(r.addr)] = sts::decode(v, r.sign_bit);
  }
  return out;
}

json StudioServer::scan() {
  BusLease lease(loop_, opt_.lease_timeout_ms);
  const sts::BusStats before = robot_.bus().stats();
  json ids = json::array();
  try {
    for (int id = 0; id < 254; ++id) {
      lease.check_abort();
      if (!robot_.bus().scan(static_cast<std::uint8_t>(id), static_cast<std::uint8_t>(id)).empty()) ids.push_back(id);
    }
  } catch (...) {
    robot_.bus().set_stats(before);
    throw;
  }
  robot_.bus().set_stats(before);  // missing IDs time out by design: not bus errors
  std::string bus_name = robot_.config().buses.empty() ? "main" : robot_.config().buses.front().name;
  return {{bus_name, ids}};
}

json StudioServer::wiggle(int id) {
  if (const std::string why = motion_block_reason(); !why.empty()) throw std::runtime_error("refused: " + why);
  BusLease lease(loop_, opt_.lease_timeout_ms);
  lease.flags |= ControlLoop::kLeaseMoved;
  sts::StsBus& bus = robot_.bus();
  const auto u8 = static_cast<std::uint8_t>(id);
  const bool was_on = bus.read_reg(u8, sts::kRegTorqueEnable) == 1;
  const int p = bus.read_reg(u8, sts::kRegPresentPosition);
  auto go = [&](int ticks) {
    const std::uint32_t g = sts::encode(std::clamp(ticks, 0, 4095), 15);
    const std::uint8_t data[7] = {40, static_cast<std::uint8_t>(g & 0xFF), static_cast<std::uint8_t>(g >> 8), 0, 0,
                                  500 & 0xFF, 500 >> 8};
    bus.write(u8, sts::kRegAcceleration, data);
    const std::uint8_t one = 1;
    bus.write(u8, sts::kRegTorqueEnable, std::span(&one, 1));
  };
  auto restore = [&] {
    if (!was_on) {
      sleep_until_ns(now_ns() + 200'000'000);
      const std::uint8_t zero = 0;
      bus.write(u8, sts::kRegTorqueEnable, std::span(&zero, 1));
    }
  };
  try {
    for (int k = 0; k < 5; ++k) {
      lease.check_abort();
      go(k == 4 ? p : (k % 2 == 0 ? p + 50 : p - 50));
      sleep_until_ns(now_ns() + 300'000'000);
    }
  } catch (...) {
    restore();
    throw;
  }
  restore();
  return {{"id", id}, {"present", p}};
}

// ------------------------------------------------------------------ calibration (robot_config.json)
json* StudioServer::joint_json(const std::string& name) {
  for (auto& j : cfg_["joints"])
    if (j.value("name", "") == name) return &j;
  return nullptr;
}

void StudioServer::save_config() {
  if (!opt_.save_config || opt_.config_path.empty()) return;
  namespace fs = std::filesystem;
  const fs::path p(opt_.config_path);
  if (!backed_up_ && fs::exists(p)) {  // one copy of the file as it was before this session's first edit
    char ts[32];
    std::time_t t = std::time(nullptr);
    std::strftime(ts, sizeof ts, "%Y%m%d-%H%M%S", std::localtime(&t));
    fs::copy_file(p, p.string() + ".bak-" + ts, fs::copy_options::overwrite_existing);
    backed_up_ = true;
  }
  const fs::path tmp = p.string() + ".tmp";
  {
    std::ofstream f(tmp);
    if (!f) throw std::runtime_error("cannot write " + tmp.string());
    f << cfg_.dump(1);
  }
  fs::rename(tmp, p);
}

void StudioServer::apply_joint(const json& j) {
  const int idx = mjcf_index(j.value("name", ""));
  if (idx < 0) return;
  JointConfig jc = robot_.config().joints[idx];
  jc.sign = j.value("sign", jc.sign);
  jc.zero_ticks = j.value("zero_ticks", jc.zero_ticks);
  jc.min_rad = rad(j.value("min_deg", deg(jc.min_rad)));
  jc.max_rad = rad(j.value("max_deg", deg(jc.max_rad)));
  jc.square_rad = rad(j.value("square_deg", 0.0));
  auto opt = [&](const char* k) -> std::optional<double> {
    if (!j.contains(k) || j[k].is_null()) return std::nullopt;
    return rad(j[k].get<double>());
  };
  jc.startup_rad = opt("startup_deg");
  jc.rest_rad = opt("rest_deg");
  robot_.setJointConfig(idx, jc);
}

namespace {
/// johnny-agent remap_angles: re-express saved angles for a new zero / sign so they keep pointing at the same
/// physical servo position. Keys in `keep` were just set in the new frame and are left alone.
void remap_angles(json& j, double new_zero, int new_sign, const std::set<std::string>& keep) {
  for (const char* k : {"min_deg", "max_deg", "startup_deg", "rest_deg"}) {
    if (keep.count(k) || !j.contains(k) || j[k].is_null()) continue;
    const int ticks = rad_to_ticks(rad(j[k].get<double>()), j["zero_ticks"].get<double>(), j["sign"].get<int>());
    j[k] = round_to(deg(ticks_to_rad(ticks, new_zero, new_sign)), 2);
  }
  if (j["min_deg"].get<double>() > j["max_deg"].get<double>()) std::swap(j["min_deg"], j["max_deg"]);
}
}  // namespace

json StudioServer::set_zero(int id, const std::string& method) {
  if (method != "servo" && method != "software") throw std::invalid_argument("method must be 'servo' or 'software'");
  BusLease lease(loop_, opt_.lease_timeout_ms);
  std::lock_guard lk(cfg_mu_);
  json* jp = nullptr;
  for (auto& j : cfg_["joints"])
    if (j.value("id", -1) == id) jp = &j;
  if (!jp) throw std::invalid_argument("servo " + std::to_string(id) + " is not in robot_config.json");
  json& j = *jp;
  sts::StsBus& bus = robot_.bus();
  const auto u8 = static_cast<std::uint8_t>(id);
  const int present = bus.read_reg(u8, sts::kRegPresentPosition);
  const double sq = rad(j.value("square_deg", 0.0));
  const int sign = j.value("sign", 1);
  // the servo's current position is the SQUARE pose: q = square_deg there (not 0)
  const int new_zero = rad_to_ticks(-sq, present, sign);
  remap_angles(j, new_zero, sign, {"min_deg", "max_deg"});  // limits are MJCF angles: unchanged
  if (method == "servo") {  // torque register = 128: the servo stores an offset so present reads 2048
    const std::uint8_t cal = 128;
    bus.write(u8, sts::kRegTorqueEnable, std::span(&cal, 1), 150'000'000);
    sleep_until_ns(now_ns() + 100'000'000);
    j["zero_ticks"] = rad_to_ticks(-sq, 2048, sign);
  } else {
    j["zero_ticks"] = new_zero;
  }
  save_config();
  apply_joint(j);
  lease.flags |= ControlLoop::kLeaseRecalibrated | ControlLoop::kLeaseMoved;
  return {{"id", id}, {"method", method}, {"zero_ticks", j["zero_ticks"]}, {"square_deg", j.value("square_deg", 0.0)},
          {"present", bus.read_reg(u8, sts::kRegPresentPosition)}};
}

json StudioServer::update_joint(const std::string& name, const json& fields) {
  BusLease lease(loop_, opt_.lease_timeout_ms);  // the loop must not use the joint while its calibration changes
  std::lock_guard lk(cfg_mu_);
  json* jp = joint_json(name);
  if (!jp) throw std::invalid_argument("unknown joint '" + name + "'");
  json& j = *jp;
  json f = fields;
  std::set<std::string> keep;
  for (auto& [k, v] : fields.items()) keep.insert(k);
  const int old_sign = j.value("sign", 1);
  const bool flip = f.contains("sign") && f["sign"].get<int>() != old_sign;
  if (flip && !f.contains("zero_ticks")) {
    // a direction flip pivots about the marked SQUARE pose, not about MJCF q = 0 (johnny-agent semantics)
    const double sq_deg = f.contains("square_deg") ? f["square_deg"].get<double>() : j.value("square_deg", 0.0);
    const double sq_t = rad(sq_deg) * kTicksPerRad;
    f["zero_ticks"] = static_cast<int>(std::lround(j["zero_ticks"].get<double>() + old_sign * sq_t - f["sign"].get<int>() * sq_t));
  }
  if (flip) {  // NOT the agent's behaviour: limits are MJCF joint angles, a sign flip must not mirror them
    keep.insert("min_deg");
    keep.insert("max_deg");
  }
  if (f.contains("zero_ticks") || f.contains("sign"))
    remap_angles(j, f.value("zero_ticks", j["zero_ticks"].get<double>()), f.value("sign", old_sign), keep);
  const int old_id = j.value("id", -1);
  const std::string old_bus = j.value("bus", "main");
  for (const char* k : {"id", "bus", "sign", "zero_ticks", "min_deg", "max_deg", "startup_deg", "rest_deg", "square_deg"})
    if (f.contains(k)) j[k] = f[k];
  if (j["min_deg"].get<double>() > j["max_deg"].get<double>())
    throw std::invalid_argument("min " + j["min_deg"].dump() + " is above max " + j["max_deg"].dump());
  save_config();
  apply_joint(j);
  lease.flags |= ControlLoop::kLeaseRecalibrated;
  json out = j;
  if (j.value("id", -1) != old_id || j.value("bus", "main") != old_bus) out["restart_required"] = true;  // id / bus
  return out;
}

// ------------------------------------------------------------------ gestures
json StudioServer::go_pose(const std::string& pose) {
  const char* key = pose == "startup" ? "startup_deg" : pose == "rest" ? "rest_deg" : nullptr;
  if (!key) throw std::invalid_argument("pose must be 'startup' or 'rest'");
  json q = json::object();
  {
    std::lock_guard lk(cfg_mu_);
    for (const auto& j : cfg_["joints"])
      if (j.contains(key) && !j[key].is_null()) q[j["name"].get<std::string>()] = rad(j[key].get<double>());
  }
  if (q.empty()) throw std::invalid_argument("no joint has a " + pose + " position yet (servo -> Settings)");
  return play_gesture({{"name", pose + " pose"}, {"lead_in", 1.5}, {"loops", 1}, {"keyframes", {{{"t", 0.0}, {"q", q}}}}});
}

json StudioServer::play_gesture(const json& g) {
  if (const std::string why = motion_block_reason(); !why.empty()) throw std::runtime_error("refused: " + why);
  if (!g.contains("keyframes") || !g["keyframes"].is_array()) throw std::invalid_argument("gesture needs keyframes");
  stop_gesture();
  std::lock_guard lk(gest_mu_);
  gest_cancel_ = false;
  gest_running_ = true;
  gest_th_ = std::thread([this, g] { run_gesture(g); });
  return {{"name", g.value("name", "")}, {"keyframes", g["keyframes"].size()}};
}

void StudioServer::stop_gesture() {
  std::thread th;
  {
    std::lock_guard lk(gest_mu_);
    gest_cancel_ = true;
    th = std::move(gest_th_);
  }
  if (th.joinable() && th.get_id() != std::this_thread::get_id()) th.join();
  else if (th.joinable()) th.detach();
}

void StudioServer::run_gesture(json g) {
  const std::string name = g.value("name", "");
  std::vector<json> kfs(g["keyframes"].begin(), g["keyframes"].end());
  std::stable_sort(kfs.begin(), kfs.end(), [](const json& a, const json& b) { return a.value("t", 0.0) < b.value("t", 0.0); });
  const JohnnyState s0 = robot_.state().latest();
  std::map<std::string, double> start;
  for (int j = 0; j < kNumJoints; ++j)
    if (s0.online[j]) start[std::string(kMjcfJointNames[j])] = s0.q[j];
  // lead-in (johnny-agent lead_in_time): >= g.lead_in, and slow enough that the min-jerk peak speed
  // (1.875 * delta / T) stays under lead_in_speed
  double delta = 0;
  if (!kfs.empty())
    for (auto& [n, v] : kfs[0]["q"].items()) delta = std::max(delta, std::abs(v.get<double>() - (start.count(n) ? start[n] : 0.0)));
  const double t_first = kfs.empty() ? 0.0 : kfs[0].value("t", 0.0);
  const double lead = std::max(g.value("lead_in", 1.0), 1.875 * delta / std::max(0.1, opt_.lead_in_speed) - t_first);
  std::uint32_t mask = 0;
  for (const auto& k : kfs)
    for (auto& [n, v] : k["q"].items())
      if (int j = mjcf_index(n); j >= 0 && robot_.config().joints[j].present) mask |= 1u << j;
  std::vector<double> times{0.0};
  std::vector<std::array<double, kNumJoints>> poses(1);
  for (int j = 0; j < kNumJoints; ++j) poses[0][j] = s0.q[j];
  for (const auto& k : kfs) {
    std::array<double, kNumJoints> p = poses.back();
    for (auto& [n, v] : k["q"].items())
      if (int j = mjcf_index(n); j >= 0) p[j] = v.get<double>();
    times.push_back(lead + k.value("t", 0.0));
    poses.push_back(p);
  }
  const double total = times.back();
  const int loops = std::max(1, g.value("loops", 1));
  emit({{"type", "event"}, {"event", "gesture_started"}, {"name", name}, {"duration", total}});
  auto finish = [&](const char* ev, const std::string& why) {
    {
      std::lock_guard lk(gest_mu_);
      gest_state_ = nullptr;
    }
    json e = {{"type", "event"}, {"event", ev}, {"name", name}};
    if (!why.empty()) e["reason"] = why;
    emit(e);
    gest_running_ = false;
  };
  bool first = true;
  for (int loop = 0; loop < loops; ++loop) {
    const Nanos t0 = now_ns();
    for (int k = 0;; ++k) {
      const double t = ns_to_s(now_ns() - t0);
      if (gest_cancel_) return finish("gesture_stopped", "");
      if (t > total) break;
      if (std::string why = motion_block_reason(); !why.empty()) return finish("gesture_stopped", why);
      std::size_t i = 0;
      while (i + 2 < times.size() && t >= times[i + 1]) ++i;
      const double u = minjerk((t - times[i]) / std::max(1e-6, times[i + 1] - times[i]));
      Command c{Command::Kind::OperatorJoints};
      c.mask = mask;
      c.torque_on = first;
      for (int j = 0; j < kNumJoints; ++j) c.q[j] = poses[i][j] * (1 - u) + poses[i + 1][j] * u;
      loop_.post(c);
      first = false;
      {
        std::lock_guard lk(gest_mu_);
        gest_state_ = {{"name", name}, {"t", round_to(t, 3)}, {"duration", total}, {"loop", loop}};
      }
      sleep_until_ns(t0 + static_cast<Nanos>(k + 1) * 20'000'000);
    }
    if (loops > 1) {
      times[0] = 0.0;
      poses[0] = poses.back();
    }
  }
  finish("gesture_done", "");
}

// ------------------------------------------------------------------ v2: skills, power
json StudioServer::skill(const json& msg) {
  if (!skills_) throw std::runtime_error("no skill layer (start johnny-core with --skills)");
  const std::string name = msg.at("name").get<std::string>();
  stop_gesture();
  Command c = Command::make_skill(name.c_str(), msg.value("vx", 0.0), msg.value("vy", 0.0), msg.value("yaw", 0.0),
                                  msg.value("depth", 0.0), msg.value("side", 0));
  c.req_id = ++req_id_;
  loop_.post(c);
  const Nanos deadline = now_ns() + 1'000'000'000;
  while (now_ns() < deadline) {
    const SkillStatus st = skills_->status();
    if (st.last_req_id == c.req_id) {
      if (static_cast<SkillManager::Status>(st.last_status) == SkillManager::Status::Rejected)
        throw std::runtime_error(std::string("rejected: ") + st.last_text.data());
      return {{"skill", name}, {"status", skill_status_name(st.last_status)}, {"text", st.last_text.data()},
              {"clamped", st.last_clamped}};
    }
    sleep_until_ns(now_ns() + 5'000'000);
  }
  return {{"skill", name}, {"status", "posted"}, {"text", "no answer from the skill layer within 1 s"}};
}

json StudioServer::power(const std::string& action) {
  if (action != "shutdown" && action != "reboot") throw std::invalid_argument("action must be 'shutdown' or 'reboot'");
#ifdef __linux__
  if (opt_.mock) throw std::runtime_error("refused: this is not the robot (mock)");
  const std::string verb = action == "shutdown" ? "poweroff" : "reboot";
  if (std::system(("sudo -n -l /usr/bin/systemctl " + verb + " >/dev/null 2>&1").c_str()) != 0)
    throw std::runtime_error("no permission: run install_pi.sh again (it allows the agent to power off the Pi)");
  stop_gesture();
  emit({{"type", "event"}, {"event", "power"}, {"action", action}});
  std::thread([verb] {
    std::this_thread::sleep_for(std::chrono::seconds(1));
    [[maybe_unused]] int rc = std::system(("sudo -n /usr/bin/systemctl " + verb + " &").c_str());
  }).detach();
  return {{"action", action}, {"in_s", 1.0}};
#else
  throw std::runtime_error("refused: this is not the robot (mock agent / not a Pi)");
#endif
}

}  // namespace johnny
