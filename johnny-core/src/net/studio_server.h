#pragma once
// Studio protocol server (M4, ARCHITECTURE.md §13): johnny-core speaks johnny-agent's wire protocol on WS :8765,
// so ONE process owns the servo bus / IMU / INA226 and Johnny Studio keeps working while Johnny walks.
//   -> {"cmd": "...", "rid": 7, ...}       <- {"type": "reply", "rid": 7, "ok": true, "result": ...} | ok false + error
//   <- {"type": "hello", ...} on connect   <- {"type": "telemetry", ...} at telemetry_hz (20)
//   <- {"type": "event", "event": "gesture_started|gesture_done|gesture_stopped|overtemp|power|alert", ...}
// Messages start with `{"type": "<type>"` exactly like Python's json.dumps (Studio's recorder and UART framing
// look for that prefix). Telemetry has the agent's shape (servos[], power{}, imu{}, gesture, bus_errors, system)
// plus a `core` block (v2: source, skill, posture, tilt, safety flags, loop timing); Studio ignores extra fields.
//
// Who touches the bus: nothing here writes the servo bus while the loop runs.
//   * motion (set_joints, set_position, go_pose, play_gesture, torque) -> Command::Operator* on the RT command
//     queue -> OperatorSource -> all safety stages (rate limit, joint limits, self-collision block)
//   * register / calibration tools (read_reg, write_reg, read_all_regs, scan, wiggle, set_zero, update_joint)
//     -> ControlLoop::acquire_bus(): the loop pauses between ticks while the worker thread owns the bus
// Authority: while a skill runs (walk, squat, getup ...), motion and bus tools are REFUSED with the reason;
// stop (-> SkillStop, or hold) and torque off always win. `estop` (v2) latches torque off.
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>

#include <nlohmann/json.hpp>

#include "alerts/alert_bus.h"
#include "control/control_loop.h"
#include "net/ws_server.h"

namespace johnny {

class SkillManager;

struct StudioOptions {
  std::string host = "0.0.0.0";
  int port = 8765;
  double telemetry_hz = 20;
  std::string config_path;   ///< robot_config.json: sent in hello, edited by update_joint / set_zero
  bool save_config = true;   ///< false: edits stay in memory (mock with the test config)
  bool mock = false;
  int lease_timeout_ms = 500;
  double lead_in_speed = 1.0;  ///< rad/s, gesture lead-in peak speed (robot_config safety.lead_in_speed)
};

class StudioServer {
 public:
  StudioServer(Robot& robot, ControlLoop& loop, SkillManager* skills, StudioOptions opt);
  ~StudioServer();
  StudioServer(const StudioServer&) = delete;
  StudioServer& operator=(const StudioServer&) = delete;

  bool start(std::string* err = nullptr);
  void stop();
  int port() const { return ws_ ? ws_->port() : 0; }
  std::size_t clients() const { return ws_ ? ws_->clients() : 0; }

  nlohmann::json hello() const;
  nlohmann::json telemetry();
  /// One command, run on the calling thread (blocking ones included). Throws on error (-> ok:false reply).
  nlohmann::json handle(const nlohmann::json& msg);
  /// json -> text with `{"type": "<type>", ` first, Python-style.
  static std::string encode(const nlohmann::json& m);
  bool gesture_running() const { return gest_running_.load(); }
  /// "" if Studio may move joints / use the bus now, else why not.
  std::string motion_block_reason() const;

 private:
  void on_text(WsServer::ClientId c, const std::string& text);
  void worker();
  void emit(const nlohmann::json& ev);
  void on_alert(const Alert& a);

  // commands
  nlohmann::json torque(const nlohmann::json& msg);
  nlohmann::json set_joints(const nlohmann::json& msg);
  nlohmann::json set_position(const nlohmann::json& msg);
  nlohmann::json stop_cmd();
  nlohmann::json read_all_regs(int id);
  nlohmann::json scan();
  nlohmann::json wiggle(int id);
  nlohmann::json set_zero(int id, const std::string& method);
  nlohmann::json update_joint(const std::string& name, const nlohmann::json& fields);
  nlohmann::json go_pose(const std::string& pose);
  nlohmann::json skill(const nlohmann::json& msg);
  nlohmann::json power(const std::string& action);

  // gestures (own thread, posts OperatorJoints at 50 Hz)
  nlohmann::json play_gesture(const nlohmann::json& g);
  void stop_gesture();
  void run_gesture(nlohmann::json g);

  // config
  nlohmann::json* joint_json(const std::string& name);  ///< cfg_mu_ held
  void save_config();                                    ///< cfg_mu_ held
  void apply_joint(const nlohmann::json& j);             ///< bus lease held: JointConfig from the JSON
  int index_of_id(int id) const;
  std::uint32_t mask_of_ids(const nlohmann::json& ids, nlohmann::json* used) const;

  Robot& robot_;
  ControlLoop& loop_;
  SkillManager* skills_;
  StudioOptions opt_;
  std::unique_ptr<WsServer> ws_;
  Subscription alerts_sub_;

  mutable std::mutex cfg_mu_;
  nlohmann::json cfg_;
  bool backed_up_ = false;

  std::mutex q_mu_;
  std::condition_variable q_cv_;
  std::deque<std::pair<WsServer::ClientId, nlohmann::json>> queue_;
  std::atomic<bool> running_{false};
  std::thread worker_;

  std::mutex gest_mu_;  ///< gest_th_ + gest_state_
  std::thread gest_th_;
  std::atomic<bool> gest_cancel_{false}, gest_running_{false};
  nlohmann::json gest_state_;

  Nanos next_tel_ = 0, last_tel_ = 0;
  double energy_wh_ = 0;
  std::atomic<double> yaw_offset_deg_{0};
  std::atomic<std::uint32_t> req_id_{0x5000};
};

/// Pi health like johnny-agent's system_stats(): uptime, CPU temperature, Wi-Fi dBm, load (what exists).
nlohmann::json system_stats();

}  // namespace johnny
