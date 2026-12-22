#include "skills/policy_skill.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "robot/robot.h"

namespace johnny {

PolicySkill::PolicySkill(std::string name, std::shared_ptr<const policy::PolicyExport> ex, CommandRange range,
                         Options opt)
    : name_(std::move(name)), ex_(std::move(ex)), rt_(*ex_), range_(range), opt_(opt) {
  policy::JointVec ref = policy::ref_offsets(ex_->ref, 0.0, Vec3{0, 0, 0}, true);
  for (int j = 0; j < kNumJoints; ++j)
    start_pose_[j] = std::clamp(ex_->q_default[j] + ref[j], ex_->ctrl_lo[j], ex_->ctrl_hi[j]);
  cmd_ = range_.neutral;
}

Preconditions PolicySkill::preconditions() const {
  Preconditions p;
  p.postures = opt_.postures;
  p.battery_not_critical = true;
  p.imu_ok = true;
  p.no_fault_in_resources = true;
  p.max_tilt_deg = 20;
  return p;
}

Readiness PolicySkill::canRun(const JohnnyState& s) const {
  Readiness r = Skill::canRun(s);
  if (!s.imu_fresh && s.imu.ok) r.fail("IMU sample stale");
  return r;
}

Vec3 PolicySkill::clamp_cmd(const Vec3& c, bool& clamped) const {
  Vec3 o;
  clamped = false;
  for (int i = 0; i < 3; ++i) {
    o[i] = std::clamp(c[i], range_.lo[i], range_.hi[i]);
    clamped |= o[i] != c[i];
  }
  return o;
}

bool PolicySkill::set_params(const SkillParams& p) {
  Vec3 c{0, 0, 0};
  switch (ex_->skill) {
    case policy::SkillKind::Walk: c = {p.vx, p.vy, p.yaw}; break;
    case policy::SkillKind::Squat: c = {p.depth, 0, 0}; break;
    case policy::SkillKind::OneLeg: c = {static_cast<double>(p.side), 0, 0}; break;
    case policy::SkillKind::GetUp: break;  // no command (the script + policy run on their own)
  }
  bool clamped = false;
  cmd_ = clamp_cmd(c, clamped);
  // a new non-neutral command cancels a stop (a zero / decayed velocity must not: the hand-over is waiting on it)
  if (phase_ == Phase::Stopping && opt_.can_stand && cmd_ != range_.neutral) phase_ = Phase::Run;
  if (phase_ == Phase::Stopping) cmd_ = range_.neutral;
  if (ex_->skill == policy::SkillKind::OneLeg) cmd_[0] = std::round(cmd_[0]);
  return clamped;
}

void PolicySkill::enter(SkillContext& ctx, const JohnnyState& s) {
  dt_ = ctx.dt;
  t_ = settle_t_ = rest_t_ = 0;
  failure_[0] = 0;
  if (ctx.robot) {
    JointMask m{};
    for (int j = 0; j < kNumJoints; ++j) m[j] = s.online[j];
    ctx.robot->jointBus().setTorque(true, m);
  }
  if (hot_) {
    hot_ = false;
    rt_.reset(s.imu.yaw);
    // a_f = 0, prev_action = 0, the rate limit continues from the current target, the gait phase carries over
    policy::JointVec zero{};
    policy::JointVec tgt{};
    for (int j = 0; j < kNumJoints; ++j) tgt[j] = s.torque[j] ? s.target[j] : s.q[j];
    rt_.set_state(zero, tgt, zero, hot_phase_);
    applied_ = {hot_v_, 0, 0};
    hot_hold_ = opt_.handover_in_hold_s;
    ramping_ = true;
    phase_ = Phase::Run;
    return;
  }
  blend_from_ = s.q;
  phase_ = Phase::Blend;
}

void PolicySkill::start_policy(const JohnnyState& s) {
  rt_.reset(s.imu.yaw);
  applied_ = cmd_;
  ramping_ = false;
  rt_.set_command(applied_);
  phase_ = Phase::Run;
}

void PolicySkill::set_hot_start(double phase, double v) {
  hot_ = true;
  hot_phase_ = phase;
  hot_v_ = v;
}

void PolicySkill::request_handover(double v) {
  if (!learned() || phase_ == Phase::Handover) return;
  cmd_ = {v, 0, 0};
  bool c = false;
  cmd_ = clamp_cmd(cmd_, c);
  ramping_ = true;
  handover_t_ = 0;
  phase_ = Phase::Handover;
}

void PolicySkill::ramp_toward(const Vec3& goal) {
  bool done = true;
  for (int i = 0; i < 3; ++i) {
    double step = opt_.ramp_rate[i] * dt_;
    applied_[i] = std::clamp(goal[i], applied_[i] - step, applied_[i] + step);
    done &= applied_[i] == goal[i];
  }
  if (done && phase_ != Phase::Handover) ramping_ = false;
}

void PolicySkill::step(const JohnnyState& s, JointTargets& desired, JointMask& drive) {
  for (int j = 0; j < kNumJoints; ++j) drive[j] = s.online[j];
  switch (phase_) {
    case Phase::Idle:
    case Phase::Failed:
      desired = s.q;
      return;
    case Phase::Blend: {
      t_ += dt_;
      double x = policy::minjerk(std::min(1.0, t_ / opt_.blend_s));
      for (int j = 0; j < kNumJoints; ++j) desired[j] = blend_from_[j] + (start_pose_[j] - blend_from_[j]) * x;
      if (t_ >= opt_.blend_s) phase_ = Phase::Settle;
      return;
    }
    case Phase::Settle:
      desired = start_pose_;
      t_ += dt_;
      settle_t_ = s.tilt_deg < opt_.settle_tilt_deg ? settle_t_ + dt_ : 0.0;
      if (settle_t_ >= opt_.settle_s) {
        start_policy(s);
      } else if (t_ >= opt_.blend_s + opt_.settle_timeout_s) {
        std::snprintf(failure_.data(), failure_.size(), "tilt %.1f deg > %.1f after the start blend", s.tilt_deg,
                      opt_.settle_tilt_deg);
        phase_ = Phase::Failed;
      }
      return;
    case Phase::Run:
    case Phase::Stopping:
    case Phase::Handover: {
      if (hot_hold_ > 0) {
        hot_hold_ -= dt_;  // incoming side of a hand-over: hold the matched speed first
      } else if (ramping_) {
        ramp_toward(cmd_);
      } else {
        applied_ = cmd_;
      }
      if (phase_ == Phase::Handover && applied_ == cmd_) handover_t_ += dt_;
      rt_.set_command(applied_);
      policy::PolicyInputs in;
      in.gravity_b = s.imu.gravity_b;
      in.gyro_b = s.imu.gyro_b;
      in.yaw = s.imu.yaw;
      in.q = s.q;
      in.dq = s.dq;
      desired = rt_.step(in);
      rest_t_ = at_rest() ? rest_t_ + dt_ : 0.0;
      return;
    }
  }
}

bool PolicySkill::at_rest() const {
  switch (ex_->skill) {
    case policy::SkillKind::Walk: return rt_.standing() && rt_.phase() == 0.0;
    case policy::SkillKind::Squat: {
      const auto& q = rt_.squat_state();
      return q.depth_cmd == 0.0 && q.move_t >= ex_->squat.move_s;
    }
    case policy::SkillKind::OneLeg: {
      const auto& o = rt_.oneleg_state();
      return o.cmd_side == 0 && o.p <= 0.0;
    }
    case policy::SkillKind::GetUp: return true;  // GetUpSkill finishes on its own (done / failed), never "stops"
  }
  return true;
}

void PolicySkill::request_exit() {
  if (phase_ == Phase::Run && opt_.can_stand) {
    cmd_ = range_.neutral;
    phase_ = Phase::Stopping;
  }
}

bool PolicySkill::can_exit_now() const {
  switch (phase_) {
    case Phase::Run: return false;  // a running policy leaves only via Stopping or Handover
    case Phase::Stopping: return rest_t_ >= opt_.settle_exit_s;
    case Phase::Handover: return handover_t_ >= opt_.handover_hold_s;
    default: return true;  // blend / settle / failed: nothing learned is running yet
  }
}

void PolicySkill::exit(SkillContext&) {
  phase_ = Phase::Idle;
  cmd_ = applied_ = range_.neutral;
  ramping_ = false;
  hot_hold_ = 0;
}

bool PolicySkill::limits(JointTargets& lo, JointTargets& hi) const {
  if (!learned()) return false;
  lo = ex_->ctrl_lo;
  hi = ex_->ctrl_hi;
  return true;
}

// ---- named skills: trained command ranges (johnny-rl: omni vx -0.15..0.2, vy +-0.08, yaw +-0.6)
WalkSkill::WalkSkill(std::shared_ptr<const policy::PolicyExport> ex)
    : PolicySkill("walk", std::move(ex), CommandRange{{-0.15, -0.08, -0.6}, {0.2, 0.08, 0.6}, {0, 0, 0}}) {}

namespace {
PolicySkill::Options run_opts() {
  PolicySkill::Options o;
  o.postures = posture_bit(Posture::Walking) | posture_bit(Posture::Standing);
  o.can_stand = false;
  return o;
}
PolicySkill::Options squat_opts() {
  PolicySkill::Options o;
  o.postures = kUpright | posture_bit(Posture::Squatting);
  return o;
}
PolicySkill::Options oneleg_opts() {
  PolicySkill::Options o;
  o.postures = kUpright | posture_bit(Posture::OneLeg);
  return o;
}
}  // namespace

// run_e1b was trained only fast-forward: never below 0.2 m/s, never stop or go backward (johnny-rl)
RunSkill::RunSkill(std::shared_ptr<const policy::PolicyExport> ex)
    : PolicySkill("run", std::move(ex), CommandRange{{0.2, 0, -0.15}, {0.35, 0, 0.15}, {0.2, 0, 0}}, run_opts()) {}
SquatSkill::SquatSkill(std::shared_ptr<const policy::PolicyExport> ex)
    : PolicySkill("squat", std::move(ex), CommandRange{{0, 0, 0}, {1, 0, 0}, {0, 0, 0}}, squat_opts()) {}
OneLegSkill::OneLegSkill(std::shared_ptr<const policy::PolicyExport> ex)
    : PolicySkill("oneleg", std::move(ex), CommandRange{{-1, 0, 0}, {1, 0, 0}, {0, 0, 0}}, oneleg_opts()) {}

// ---- get-up
GetUpSkill::GetUpSkill(std::shared_ptr<const policy::PolicyExport> ex, Options opt)
    : ex_(std::move(ex)), rt_(*ex_), opt_(opt) {
  if (ex_->skill != policy::SkillKind::GetUp) throw std::runtime_error("GetUpSkill: export is not a getup policy");
}

Preconditions GetUpSkill::preconditions() const {
  Preconditions p;
  // also from Sitting = StandFromSit (johnny-rl: the face-up chain from the sit pose stands 10/10, 19/20 perturbed)
  p.postures = posture_bit(Posture::LyingFaceUp) | posture_bit(Posture::LyingFaceDown) |
               posture_bit(Posture::LyingSide) | posture_bit(Posture::Fallen) | posture_bit(Posture::Sitting);
  p.fall_detection = false;
  p.imu_ok = true;
  p.battery_not_critical = true;
  p.no_fault_in_resources = true;
  return p;
}

bool GetUpSkill::limits(JointTargets& lo, JointTargets& hi) const {
  if (!running_) return false;
  lo = ex_->ctrl_lo;
  hi = ex_->ctrl_hi;
  return true;
}

void GetUpSkill::enter(SkillContext& ctx, const JohnnyState& s) {
  if (ctx.robot) {
    JointMask m{};
    for (int j = 0; j < kNumJoints; ++j) m[j] = s.online[j];
    ctx.robot->jointBus().setTorque(true, m);
  }
  rt_.reset(s.imu.yaw);
  policy::JointVec tgt{};
  for (int j = 0; j < kNumJoints; ++j) tgt[j] = s.torque[j] ? s.target[j] : s.q[j];
  rt_.set_state(policy::JointVec{}, tgt, policy::JointVec{}, 0.0);
  rt_.begin_getup(s.q, s.imu.gravity_b);
  running_ = true;
  done_ = failed_ = false;
  up_t_ = 0;
  failure_ = {};
}

bool GetUpSkill::standing(const JohnnyState& s) const {
  const bool upright = s.posture == Posture::Standing || s.posture == Posture::Walking;
  if (!upright) return false;
  return !s.kin_valid || s.com_h > opt_.standing_com_frac * opt_.h0;
}

void GetUpSkill::step(const JohnnyState& s, JointTargets& desired, JointMask& drive) {
  for (int j = 0; j < kNumJoints; ++j) drive[j] = s.online[j];
  if (!running_) {
    desired = s.q;
    return;
  }
  policy::PolicyInputs in;
  in.gravity_b = s.imu.gravity_b;
  in.gyro_b = s.imu.gyro_b;
  in.yaw = s.imu.yaw;
  in.q = s.q;
  in.dq = s.dq;
  desired = rt_.step(in);
  const auto& g = rt_.getup_state();
  if (g.t < g.T_script) return;
  up_t_ = standing(s) ? up_t_ + ex_->dt : 0.0;
  if (up_t_ >= opt_.settle_standing_s) {
    done_ = true;
    return;
  }
  if (g.t >= g.T_script + ex_->getup.retry_after_s) {
    const bool low = s.kin_valid ? s.com_h < ex_->getup.retry_com_h_frac * opt_.h0
                                 : (s.posture != Posture::Standing && s.posture != Posture::Walking);
    if (!low && g.t < g.T_script + ex_->getup.hold_s) return;  // still rising: keep holding the last key
    if (g.tries < ex_->getup.retries) {
      auto st = g;
      st.tries += 1;
      rt_.set_getup_state(st);
      rt_.begin_getup(s.q, s.imu.gravity_b);  // re-detect face up / down, restart from the current pose
    } else {
      failed_ = true;
      running_ = false;
      failure_ = "not standing after the last retry";
    }
  }
}

}  // namespace johnny
