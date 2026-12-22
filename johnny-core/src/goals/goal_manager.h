#pragma once
// GoalManager: the queue in front of the SkillManager for high-level goals (ARCHITECTURE.md §10b). Sources: the
// planner (a local LLM, WS :8766 / ROS 2 action), the Studio operator, idle behaviours. It only produces skill
// requests and velocity commands for the RT command queue, never joint targets or bus commands.
//  * Goal types: skill, velocity, move_relative, wait, gesture (say / led later)
//  * lifecycle events: queued -> accepted | rejected(reasons) -> active -> succeeded | failed(reason) | cancelled |
//    preempted; every transition goes to the sinks (transports) with the goal id
//  * authority: estop > operator > planner > idle; a higher source preempts a lower one; while the operator is
//    driving, planner goals are queued or rejected (operator_override)
//  * guards: allowed types per source, params clamped to the trained ranges (and reported), mandatory timeouts on
//    motion goals, submission rate limit, queue cap, planner heartbeat (lost -> cancel + stand)
// Runs on a normal thread (update() at 10-50 Hz); all public calls are thread-safe.
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "control/command.h"
#include "robot/johnny_state.h"
#include "skills/skill_manager.h"

namespace johnny {

enum class GoalType : std::uint8_t { Skill, Velocity, MoveRelative, Wait, Gesture };
enum class GoalSource : std::uint8_t { Idle = 0, Planner = 1, Operator = 2, EStop = 3 };  ///< higher = more authority
enum class GoalStatus : std::uint8_t { Queued, Accepted, Rejected, Active, Succeeded, Failed, Cancelled, Preempted };
enum class Preempt : std::uint8_t { Queue, PreemptLower, RejectIfBusy };

std::string_view to_string(GoalType t);
std::string_view to_string(GoalSource s);
std::string_view to_string(GoalStatus s);
std::optional<GoalSource> parse_source(std::string_view s);

struct Goal {
  std::string id;  ///< "<source>:<client id>"
  GoalType type = GoalType::Wait;
  nlohmann::json params = nlohmann::json::object();
  int priority = 0;
  GoalSource source = GoalSource::Planner;
  double timeout_s = 0;
  Preempt preempt = Preempt::Queue;
  std::string after;  ///< full id of a goal that must have succeeded first
  double t_submit = 0;
};

struct GoalEvent {
  std::string id;
  GoalStatus status = GoalStatus::Queued;
  std::vector<std::string> reasons;
  std::string skill, by;
  double progress = -1;
  nlohmann::json clamped = nlohmann::json::object();  ///< {"vx": [requested, used]}
  double t = 0;
  nlohmann::json to_json() const;  ///< {"type": "goal_status", "id", "status", ...}
};

struct GoalConfig {
  std::vector<std::string> allowed_types{"skill", "velocity", "move_relative", "wait", "gesture"};  ///< planner
  double max_vx = 0.2, max_vy = 0.08, max_yaw = 0.6;  ///< <= the trained ranges (omni_e1t)
  double min_vx = -0.15;
  double heartbeat_s = 2.0;
  bool operator_override_queue = true;  ///< planner goals while the operator drives: queue (true) or reject
  std::size_t max_queue = 16;
  double max_submit_per_s = 5;
  double skill_timeout_s = 30, gesture_timeout_s = 20, wait_max_s = 600;
  double move_speed = 0.15;    ///< m/s for move_relative translation (forward)
  double turn_kp = 1.5, turn_tol_rad = 0.05, turn_min_rate = 0.15;
  static GoalConfig from_json(const nlohmann::json& j);
};

class GoalManager {
 public:
  using Post = std::function<void(const Command&)>;
  using StatusFn = std::function<SkillStatus()>;
  using StateFn = std::function<JohnnyState()>;
  using Sink = std::function<void(const GoalEvent&)>;
  struct SkillInfo {
    std::string name;
    bool transition = false;  ///< finishes by itself (sit, getup, ...): succeeded when it finishes
  };

  GoalManager(GoalConfig cfg, std::vector<SkillInfo> skills, Post post, StatusFn status, StateFn state);
  /// Skill names + transition flags from a SkillManager.
  static std::vector<SkillInfo> skills_of(const SkillManager& sm);

  /// Parse + validate + queue. `msg` is the Goal object ({"id", "type", "params", ...}). Returns the first event
  /// (queued / rejected); later transitions go to the sinks.
  GoalEvent submit(const nlohmann::json& msg, GoalSource src, double now);
  bool cancel(const std::string& id, double now, const std::string& by = "client");
  int clear(GoalSource src, double now);  ///< cancel queued + active goals of this source
  nlohmann::json list() const;             ///< {"queue": [...], "active": {...}}
  nlohmann::json status(const std::string& id) const;
  void heartbeat(GoalSource src, double now);
  void update(double now);
  void add_sink(Sink s);

 private:
  struct Active {
    Goal g;
    double t_start = 0;
    int stage = 0;  ///< per-type sub-step
    std::uint32_t req_id = 0;
    double t_stage = 0, yaw0 = 0, last_vel_t = -1;
    double vx = 0, vy = 0, yaw = 0, dur = 0;
    std::string skill;
    std::uint32_t finished_seq = 0;
    bool settled_seen = false;
  };
  void emit(GoalEvent e);
  void finish_active(GoalStatus st, double now, std::vector<std::string> reasons = {}, const std::string& by = "");
  void stop_motion(const Active& a);
  void start_next(double now);
  void step_active(double now);
  bool request_skill(Active& a, const std::string& name, const SkillParams& p);
  // skill-phase helper: 0 = waiting for the result, 1 = accepted/active, -1 = rejected (emitted)
  int poll_request(Active& a, const SkillStatus& st, double now);
  const SkillInfo* skill_info(const std::string& name) const;
  double clamp_param(const char* key, double v, double lo, double hi, nlohmann::json& clamped) const;

  mutable std::mutex mu_;
  GoalConfig cfg_;
  std::vector<SkillInfo> skills_;
  Post post_;
  StatusFn status_;
  StateFn state_;
  std::vector<Sink> sinks_;
  std::deque<Goal> queue_;
  std::optional<Active> active_;
  std::map<std::string, GoalStatus> final_;  ///< finished goals (for "after" and status queries)
  std::map<GoalSource, std::deque<double>> submits_;
  std::map<GoalSource, double> heartbeat_;
  std::uint32_t next_req_ = 1000;
};

}  // namespace johnny
