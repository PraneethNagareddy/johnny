#pragma once
// Safety layer, applied to every joint-target source after it computes targets and before the bus write.
// No skill can bypass it. Order matches the sim (rl/walk_env.py): rate limit vs the previous target, then
// joint-limit clamp.
#include <array>
#include <cstdint>
#include <string>

#include "joints/joint_map.h"
#include "robot/imu.h"
#include "sensors/imu.h"

namespace johnny {

struct SafetyConfig {
  double rate_limit_rad_s = 4.0;      ///< same as the policy pipeline
  bool fall_detection = true;         ///< per-skill: off for get-up / sit / scoot (robot lies down on purpose)
  double fall_tilt_deg = 50.0;        ///< angle between measured and nominal gravity
  double fall_hold_s = 0.06;
  double torque_off_delay_s = 0.3;    ///< after a fall: freeze targets, then legs (all) torque off
  Vec3 gravity_nominal{0, 0, -1};     ///< gravity_b when standing upright (policy.json frames.gravity_obs_nominal)
  double imu_stale_s = 0.05;
  double battery_warn_v = 10.8;       ///< 3S Li-ion under load
  double battery_critical_v = 10.2;   ///< the supervisor should sit down and refuse walking
  double battery_cutoff_v = 9.6;      ///< torque off
  double battery_hold_s = 1.0;        ///< ignore sag shorter than this
};

enum SafetyFlag : std::uint32_t {
  kFlagFallen = 1u << 0,          ///< latched
  kFlagTorqueOff = 1u << 1,       ///< latched: all torque must be off
  kFlagBatteryWarn = 1u << 2,
  kFlagBatteryCritical = 1u << 3,
  kFlagBatteryCutoff = 1u << 4,   ///< latched
  kFlagImuStale = 1u << 5,
  kFlagPowerStale = 1u << 6,
  kFlagClamped = 1u << 7,         ///< a target hit a joint limit this tick
  kFlagRateLimited = 1u << 8,     ///< a target hit the rate limit this tick
  kFlagEStop = 1u << 9,           ///< latched: operator emergency stop
  kFlagSelfCollision = 1u << 10,  ///< the target pose collides (blocked for scripted sources, alert for policies)
  kFlagServoHot = 1u << 11,       ///< a servo is at or above ServoGuardParams::limit_c
  kFlagServoOverload = 1u << 12,  ///< a servo has been above overload_frac for overload_s
};
std::string flags_to_string(std::uint32_t f);

struct SafetyInput {
  Nanos t = 0;
  std::array<double, kNumJoints> desired{};
  ImuState imu;
  PowerReading power;
};

struct SafetyOutput {
  std::array<double, kNumJoints> targets{};
  bool torque_off = false;  ///< true: send torque-off instead of goals
  std::uint32_t flags = 0;
  double tilt_deg = 0;
};

class Safety {
 public:
  Safety(const RobotConfig& cfg, SafetyConfig sc = {});
  /// Start (or restart) from the measured pose: the rate limit begins at q.
  void reset(const std::array<double, kNumJoints>& q);
  /// All checks in order (= begin, watchdogs, estop, fall_detect, battery_cutoff, rate_limit, joint_limits, finish).
  SafetyOutput step(const SafetyInput& in, double dt);

  // The same checks as separate RT stages (safety.* in config/rt_loop.json). Call begin() first, finish() last.
  void begin(const SafetyInput& in, double dt);
  void watchdogs();       ///< IMU / power freshness, tilt
  void estop() {}         ///< latched e-stop is applied in finish(); the stage exists so it shows in loop_stats
  void fall_detect();     ///< tilt > fall_tilt_deg for fall_hold_s -> latch, then torque off
  void battery_cutoff();  ///< warn / critical flags, cutoff -> torque off (latched)
  void rate_limit();      ///< |target - previous| <= rate_limit_rad_s * dt
  void joint_limits();    ///< clamp to [lo, hi]
  const SafetyOutput& finish();
  /// The working targets between begin() and finish() (guards edit them before rate_limit / joint_limits).
  std::array<double, kNumJoints>& work() { return work_; }
  void add_flags(std::uint32_t f) { f_ |= f; }
  SafetyOutput& output() { return out_; }
  /// Replace this tick's final targets (self-collision block): also becomes the rate-limit reference.
  void override_targets(const std::array<double, kNumJoints>& q) {
    out_.targets = q;
    prev_ = q;
  }
  /// Operator action (e.g. after picking Johnny up): clears latched faults. Call reset() before commanding again.
  void clear_latched();
  /// Emergency stop: torque off on the next step, latched until clear_latched().
  void trigger_estop() { latched_ |= kFlagEStop | kFlagTorqueOff; }
  /// Joint limits used for the clamp. Default: robot_config.json (MJCF limits); policy skills use the policy's
  /// ctrl range so safety never clips a target the policy expects to reach.
  void set_limits(const std::array<double, kNumJoints>& lo, const std::array<double, kNumJoints>& hi);
  void restore_limits() { lo_ = base_lo_, hi_ = base_hi_; }  ///< back to the robot_config limits
  /// New robot_config limits (Studio update_joint / set_zero, applied while the loop is paused); also active now.
  void set_base_limits(const RobotConfig& cfg) {
    for (int j = 0; j < kNumJoints; ++j) {
      base_lo_[j] = cfg.joints[j].min_rad;
      base_hi_[j] = cfg.joints[j].max_rad;
    }
    restore_limits();
  }
  const std::array<double, kNumJoints>& lo() const { return lo_; }
  const std::array<double, kNumJoints>& hi() const { return hi_; }
  SafetyConfig& config() { return sc_; }
  std::uint32_t latched() const { return latched_; }
  const std::array<std::uint64_t, kNumJoints>& clamp_counts() const { return clamp_counts_; }

 private:
  SafetyConfig sc_;
  std::array<double, kNumJoints> lo_{}, hi_{}, prev_{};
  bool have_prev_ = false;
  std::uint32_t latched_ = 0;
  double tilt_time_ = 0, fallen_time_ = 0, low_batt_time_ = 0, crit_batt_time_ = 0, warn_batt_time_ = 0;
  std::array<std::uint64_t, kNumJoints> clamp_counts_{};
  std::array<double, kNumJoints> base_lo_{}, base_hi_{};
  // per-tick work
  SafetyInput in_;
  double dt_ = 0.02;
  bool imu_fresh_ = false;
  std::uint32_t f_ = 0;
  std::array<double, kNumJoints> work_{};
  SafetyOutput out_;
};

}  // namespace johnny
