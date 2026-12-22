#pragma once
// PolicySkill: an RL policy (johnny-policy/1 export) run as a skill.
//   enter:  min-jerk blend (blend_s, default 1.5 s) from the measured pose into the policy start pose
//           q_default + ref_offsets(phase 0, cmd 0, standing) (arms at ref_arm_down); scripted (collision-blocked)
//   settle: hold the start pose until tilt < 5 deg for 0.2 s (fail after 2 s), then reset the runtime
//           (a_f, prev_action, phase, ref_yaw = current yaw) and run
//   run:    PolicyRuntime::step each tick; learned (self-collision alerts only); safety clamp = ctrl_lo/ctrl_hi
//   exit:   request_exit() -> command the neutral input (walk: v = 0, squat: depth 0, oneleg: both feet) and report
//           can_exit_now() once the policy has been standing still (phase 0) for settle_exit_s
// Walk <-> Run hand-over (johnny-rl sim test, 0/30 falls each way; every other variant fell 2-18/30):
//   outgoing: request_handover(0.2): ramp the command to vx 0.2 m/s (edge of both training ranges), hold 1.5 s
//   switch:   incoming hot_enter(phase_old, 0.2): reset, a_f = 0, prev_action = 0, q_target_prev = current target,
//             ref_yaw = current yaw, phase = phase_old (cycle fraction carried over); no blend
//   incoming: hold vx 0.2 for 1 s, then ramp to its command
// run_e1b is never commanded below 0.2 or to stand: stopping from Run = Run -> Walk (hand-over) -> stand.
#include <memory>

#include "policy/policy.h"
#include "skills/skill.h"

namespace johnny {

struct CommandRange {
  Vec3 lo{0, 0, 0}, hi{0, 0, 0};
  Vec3 neutral{0, 0, 0};  ///< the "stop" command (walk 0,0,0; run has none: exit only into walk)
};

class PolicySkill : public Skill {
 public:
  /// Policies (and their blend / settle / stop phases): alert-only overload, arms not checked (they swing).
  GuardProfile default_guard_profile() const override { return {OverloadMode::Alert, 0, false}; }
  enum class Phase : std::uint8_t { Idle, Blend, Settle, Run, Stopping, Handover, Failed };
  struct Options {
    double blend_s = 1.5;
    double settle_tilt_deg = 5.0;
    double settle_s = 0.2, settle_timeout_s = 2.0;
    double settle_exit_s = 1.0;   ///< at rest this long before another skill takes over (sim: stand + 1 s)
    double handover_v = 0.2, handover_hold_s = 1.5, handover_in_hold_s = 1.0;
    Vec3 ramp_rate{0.2, 0.2, 1.0};  ///< command ramp (per s) after a hand-over
    PostureSet postures = kUpright;
    bool can_stand = true;         ///< false for run_e1b: never command it to stop
  };
  PolicySkill(std::string name, std::shared_ptr<const policy::PolicyExport> ex, CommandRange range, Options opt);
  PolicySkill(std::string name, std::shared_ptr<const policy::PolicyExport> ex, CommandRange range)
      : PolicySkill(std::move(name), std::move(ex), range, Options{}) {}

  std::string_view name() const override { return name_; }
  ResourceSet resources() const override { return kAllLimbs; }
  Preconditions preconditions() const override;
  Readiness canRun(const JohnnyState& s) const override;
  bool set_params(const SkillParams& p) override;
  void enter(SkillContext& ctx, const JohnnyState& s) override;
  void step(const JohnnyState& s, JointTargets& desired, JointMask& drive) override;
  bool failed() const override { return phase_ == Phase::Failed; }
  std::string_view failure() const override { return failure_.data(); }
  void exit(SkillContext& ctx) override;
  Interruptible interruptible() const override { return Interruptible::SafeMoment; }
  void request_exit() override;
  bool can_exit_now() const override;
  bool learned() const override {
    return phase_ == Phase::Run || phase_ == Phase::Stopping || phase_ == Phase::Handover;
  }
  /// Outgoing side of a policy hand-over: ramp to (v, 0, 0), hold, then can_exit_now().
  void request_handover(double v);
  /// Incoming side: the next enter() starts hot with this gait phase and holds (v, 0, 0) first.
  void set_hot_start(double phase, double v);
  double gait_phase() const { return rt_.phase(); }
  bool in_handover() const { return phase_ == Phase::Handover; }
  bool limits(JointTargets& lo, JointTargets& hi) const override;
  std::uint32_t limits_version() const override { return learned() ? 1 : 0; }
  double rate_limit_rad_s() const override { return learned() ? ex_->max_ctrl_speed : 0; }

  /// Start pose of this policy (q_default + standing reference offsets).
  const JointTargets& start_pose() const { return start_pose_; }
  Phase phase() const { return phase_; }
  const Vec3& command() const { return cmd_; }
  const policy::PolicyRuntime& runtime() const { return rt_; }

 private:
  Vec3 clamp_cmd(const Vec3& c, bool& clamped) const;
  void start_policy(const JohnnyState& s);
  bool at_rest() const;
  void ramp_toward(const Vec3& goal);

  std::string name_;
  std::shared_ptr<const policy::PolicyExport> ex_;
  policy::PolicyRuntime rt_;
  CommandRange range_;
  Options opt_;
  Phase phase_ = Phase::Idle;
  JointTargets start_pose_{}, blend_from_{};
  double t_ = 0, settle_t_ = 0, rest_t_ = 0, dt_ = 0.02;
  Vec3 cmd_{0, 0, 0};       ///< requested (clamped)
  Vec3 applied_{0, 0, 0};   ///< given to the policy (= cmd_ except while ramping around a hand-over)
  bool ramping_ = false;
  double handover_t_ = 0;
  bool hot_ = false;
  double hot_phase_ = 0, hot_v_ = 0, hot_hold_ = 0;
  std::array<char, 64> failure_{};
};

/// The named policy skills (Praneeth's list). Command mapping per export kind:
/// Walk/Run: (vx, vy, yaw); Squat: depth in cmd[0]; OneLeg: side in cmd[0].
class WalkSkill final : public PolicySkill {
 public:
  explicit WalkSkill(std::shared_ptr<const policy::PolicyExport> ex);
};
class RunSkill final : public PolicySkill {
 public:
  explicit RunSkill(std::shared_ptr<const policy::PolicyExport> ex);
};
class SquatSkill final : public PolicySkill {
 public:
  explicit SquatSkill(std::shared_ptr<const policy::PolicyExport> ex);
};
class OneLegSkill final : public PolicySkill {
 public:
  explicit OneLegSkill(std::shared_ptr<const policy::PolicyExport> ex);
};

/// Get-up (getup3_e1): keyframe reference + residual policy, from lying face down / up (roll-over first) or on the
/// side. Fall detection off, never interruptible (only e-stop / safety), safety rate limit = the export's 40 rad/s.
/// After the script: standing (classifier upright, COM height > standing_com_frac * h0 when FK is attached) for
/// hold_s -> done; not standing retry_after_s after the script and COM low (or lying) -> retry from the current pose
/// with the face re-detected (max `retries`), else failed.
class GetUpSkill final : public Skill {
 public:
  struct Options {
    double h0 = 0.214;               ///< standing COM height (sim)
    double standing_com_frac = 0.85;
    double settle_standing_s = 0.5;  ///< upright this long (after the script) before done
  };
  explicit GetUpSkill(std::shared_ptr<const policy::PolicyExport> ex, Options opt);
  explicit GetUpSkill(std::shared_ptr<const policy::PolicyExport> ex) : GetUpSkill(std::move(ex), Options{}) {}
  std::string_view name() const override { return "getup"; }
  ResourceSet resources() const override { return kAllLimbs; }
  Preconditions preconditions() const override;
  std::optional<Posture> result_posture() const override { return Posture::Standing; }
  Interruptible interruptible() const override { return Interruptible::Never; }
  bool learned() const override { return running_; }
  bool limits(JointTargets& lo, JointTargets& hi) const override;
  std::uint32_t limits_version() const override { return running_ ? 3 : 0; }
  double rate_limit_rad_s() const override { return running_ ? ex_->max_ctrl_speed : 0; }
  void enter(SkillContext& ctx, const JohnnyState& s) override;
  void step(const JohnnyState& s, JointTargets& desired, JointMask& drive) override;
  bool done() const override { return done_; }
  bool failed() const override { return failed_; }
  std::string_view failure() const override { return failure_; }
  void exit(SkillContext&) override { running_ = false; }
  int tries() const { return rt_.getup_state().tries; }
  const policy::PolicyRuntime& runtime() const { return rt_; }

 private:
  bool standing(const JohnnyState& s) const;
  std::shared_ptr<const policy::PolicyExport> ex_;
  policy::PolicyRuntime rt_;
  Options opt_;
  bool running_ = false, done_ = false, failed_ = false;
  double up_t_ = 0;
  std::string_view failure_;
};

}  // namespace johnny
