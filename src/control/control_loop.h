#pragma once
// ControlLoop: the 50 Hz real-time tick, run as a tree of named stages (control/pipeline.h), depth-first:
//   input/       drain_commands (E)
//   sensing/     bus_read_fast (E, t_obs), imu_snapshot (E)
//   estimation/  core (E), foot_contact*, posture_classify, unexpected_contact*
//   control/     skill_step (E)
//   safety/      watchdogs (E), estop (E), fall_detect, battery_cutoff (E), servo_temperature_guard*,
//                servo_overload_guard*, rate_limit (E), joint_limits (E), self_collision*
//   output/      bus_write (E, t_write), publish_state (E)
//   housekeeping/ bus_read_slow, log_frame              (* = planned, listed but not implemented yet)
// E = essential: always runs, every tick, whatever the config says.
#include <atomic>
#include <functional>
#include <memory>
#include <string_view>

#include "collision/collision_iface.h"
#include "kinematics/kinematics.h"
#include "kinematics/leg_odometry.h"
#include "control/command.h"
#include "control/pipeline.h"
#include "control/rate_loop.h"
#include "control/rt_config.h"
#include "control/safety.h"
#include "control/servo_guard.h"
#include "robot/contact_detector.h"
#include "core/mpsc_queue.h"
#include "robot/robot.h"

namespace johnny {

// JointTargets: defined in robot/joint_bus.h

class TargetSource {
 public:
  virtual ~TargetSource() = default;
  virtual std::string_view name() const = 0;
  /// Called once when the source becomes active (RT thread). May write registers / torque via the JointBus.
  virtual void enter(Robot& robot, const JohnnyState& s) = 0;
  /// Desired targets for this tick (MJCF rad). `drive[j]` = this source commands joint j (others are not written).
  virtual void step(const JohnnyState& s, const Command& last_cmd, JointTargets& desired, JointMask& drive) = 0;
  /// Learned (RL policy) sources are never blocked by self-collision, only reported; scripted ones are blocked.
  virtual bool learned() const { return false; }
  /// Called (RT thread) when the source is replaced.
  virtual void leave() {}
  /// Skill / velocity commands from the queue (RT thread).
  virtual void on_command(const Command&) {}
  /// Safety clamp override (policy ctrl range). Returns false = use the config limits. Polled when version changes.
  virtual bool limits(JointTargets& /*lo*/, JointTargets& /*hi*/) const { return false; }
  virtual std::uint32_t limits_version() const { return 0; }
  /// Per-skill fall detection (off for get-up / sit / scoot). ANDed with the configured flag.
  virtual bool fall_detection() const { return true; }
  /// Servo guard / contact expectations while this source drives (default: scripted = ease, policy = alert).
  virtual GuardProfile guard_profile() const {
    return learned() ? GuardProfile{OverloadMode::Alert, 0, false} : GuardProfile{};
  }
  /// Per-source safety rate limit (rad/s); 0 = the configured value. Get-up needs 40 (fast arm throws).
  virtual double rate_limit_rad_s() const { return 0; }
};

/// Read-only: no goal writes, torque untouched. Desired = measured, so the safety rate limit tracks the pose.
class MonitorSource final : public TargetSource {
 public:
  std::string_view name() const override { return "monitor"; }
  void enter(Robot&, const JohnnyState&) override {}
  void step(const JohnnyState& s, const Command&, JointTargets& desired, JointMask& drive) override;
};

/// Torque on, hold the pose measured on enter (joints online at that moment).
class HoldSource final : public TargetSource {
 public:
  std::string_view name() const override { return "hold"; }
  void enter(Robot& robot, const JohnnyState& s) override;
  void step(const JohnnyState& s, const Command&, JointTargets& desired, JointMask& drive) override;

 private:
  JointTargets q_{};
  JointMask mask_{};
};

struct TickContext {
  std::uint64_t tick = 0;
  double dt = 0.02;
  Nanos t0 = 0, t_obs = 0, t_write = 0;
  bool bus_ok = true;
  int fresh = 0;
  ImuState imu;
  BatteryStatus battery;
  JointTargets desired{};
  JointMask drive{};
  SafetyOutput safety;
  bool torque_cut = false;
  // per-phase timing for JohnnyState (us)
  float read_us = 0, compute_us = 0, write_us = 0, slow_us = 0;
};

class ControlLoop {
 public:
  struct Options {
    double hz = 50;
    int slow_per_tick = 3;
    int overrun_alert_after = 3;  ///< consecutive overruns
    int bus_lost_after = 5;       ///< consecutive ticks with no servo answering
    int torque_off_repeat = 25;   ///< re-send torque off every N ticks while latched (SYNC_WRITE has no reply)
    int stats_every = 250;        ///< ticks between loop-stats snapshots / overrun-risk checks (5 s)
    double overrun_risk_fraction = 0.8;
    int rt_priority = 80;
    int cpu = 3;
  };
  ControlLoop(Robot& robot, SafetyConfig sc, Options opt);
  ControlLoop(Robot& robot, SafetyConfig sc) : ControlLoop(robot, sc, Options{}) {}
  explicit ControlLoop(Robot& robot) : ControlLoop(robot, SafetyConfig{}, Options{}) {}

  /// Stage config (enable / every_n_ticks / budget). Returns warnings. Call before run() (or while idle).
  std::vector<std::string> configure(const RtLoopConfig& cfg);

  /// Any thread, lock-free.
  bool post(const Command& c) { return commands_.push(c); }
  void setSource(std::unique_ptr<TargetSource> src);  ///< before run(), or from the RT thread

  /// One iteration, no waiting (tests / step-driven simulation).
  void tick();
  /// Fixed-rate loop until `stop` is set or max_seconds elapse (0 = forever). Sets up RT scheduling first.
  void run(const std::atomic<bool>& stop, double max_seconds = 0);

  /// Exact mesh self-collision for safety.self_collision (needs JOHNNY_MUJOCO). Attach before configure().
  /// The skill layer (owned by the caller, outlives the loop). Command::Skill switches the loop to it.
  void setSkillSource(TargetSource* skills) { skills_ = skills; }
  /// FK for estimation/foot_contact (foot contact, COM). Attach before configure().
  void setKinematics(std::shared_ptr<class Kinematics> k) { kin_ = std::move(k); }
  void setCollisionChecker(std::shared_ptr<class SelfCollisionChecker> c) { collision_ = std::move(c); }
  Safety& safety() { return safety_; }
  ServoGuard& servoGuard() { return guard_; }
  const RateLoop& rate() const { return rate_; }
  const Pipeline& pipeline() const { return pipeline_; }
  /// Any thread: the per-stage table (refreshed every stats_every ticks and at the end of run()).
  std::string loop_stats() const { return pipeline_.table(); }
  const JohnnyState& lastState() const { return robot_.state().current(); }
  std::string_view sourceName() const { return source_ ? source_->name() : "none"; }

 private:
  void build_pipeline();
  void handle(const Command& c);
  void switch_source(std::unique_ptr<TargetSource> src);
  void housekeeping();

  Robot& robot_;
  Options opt_;
  Safety safety_;
  ServoGuard guard_;
  ContactDetector contact_;
  void publish_guard_events();
  RateLoop rate_;
  Pipeline pipeline_;
  MpscQueue<Command> commands_{64};
  std::unique_ptr<TargetSource> source_, pending_;
  Command last_cmd_;
  TickContext ctx_;
  std::uint64_t tick_ = 0;
  Nanos last_tick_t_ = 0;
  float last_period_us_ = 0;
  std::uint32_t prev_flags_ = 0;
  double prev_tilt_ = 0;
  int no_reply_ticks_ = 0;
  LatencyHist tick_hist_;
  std::shared_ptr<class SelfCollisionChecker> collision_;
  TargetSource* skills_ = nullptr;
  std::shared_ptr<class Kinematics> kin_;
  FootContactParams fc_params_;
  LegOdometry odom_;
  bool base_fall_detection_ = true;
  double base_rate_limit_ = 4.0;
  std::uint32_t limits_ver_ = ~0u;
  struct CollisionParams {
    bool block_policy = false, block_scripted = true;
    double margin_m = 0;
  } coll_;
  JointTargets last_safe_{};
  std::uint64_t coll_ticks_ = 0;
  bool coll_alerted_ = false;
  EdgeTrigger torque_off_edge_, overrun_edge_, bus_lost_edge_, overrun_risk_edge_;
};

}  // namespace johnny
