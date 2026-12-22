#include "robot/state_estimator.h"

#include <cmath>
#include <cstdio>
#include <cstring>

#include "control/safety.h"
#include "robot/joint.h"
#include "robot/limbs.h"

namespace johnny {

std::string_view to_string(Posture p) {
  switch (p) {
    case Posture::Unknown: return "unknown";
    case Posture::Standing: return "standing";
    case Posture::Walking: return "walking";
    case Posture::Squatting: return "squatting";
    case Posture::OneLeg: return "one_leg";
    case Posture::Sitting: return "sitting";
    case Posture::LyingFaceUp: return "lying_face_up";
    case Posture::LyingFaceDown: return "lying_face_down";
    case Posture::Fallen: return "fallen";
    case Posture::Falling: return "falling";
    case Posture::LyingSide: return "lying_side";
  }
  return "unknown";
}
std::string_view to_string(Motion m) { return m == Motion::Still ? "still" : "moving"; }
std::string_view to_string(Health h) { return h == Health::Ok ? "ok" : h == Health::Degraded ? "degraded" : "fault"; }

StateEstimator::StateEstimator(AlertBus* alerts, PostureParams p) : alerts_(alerts), p_(p) {}

void StateEstimator::raise(AlertType t, Severity sev, std::string_view text, double v, int joint, int id) {
  if (alerts_) alerts_->publish(Alert::make(t, sev, "state", text, v, joint, id));
}

Posture StateEstimator::classify(const JohnnyState& s) const {
  // Rules and thresholds tuned on johnny-rl's labelled sim data (rl/exports/posture/posture.csv, tests/test_posture.cpp)
  if (s.safety_flags & kFlagFallen) return Posture::Fallen;
  if (!s.imu.ok) return Posture::Unknown;
  const Vec3& g = s.imu.gravity_b;
  const Vec3& w = s.imu.gyro_b;
  const double rate = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
  if (s.tilt_deg > p_.falling_tilt_deg && rate > p_.falling_gyro_rad_s) return Posture::Falling;
  if (s.tilt_deg > p_.lying_tilt_deg) {
    // which body axis points down: forward axis -> face up / down, lateral axis -> side
    const Vec3& f = p_.fwd_b;
    const Vec3 lat{f[1] * p_.gravity_nominal[2] - f[2] * p_.gravity_nominal[1],
                   f[2] * p_.gravity_nominal[0] - f[0] * p_.gravity_nominal[2],
                   f[0] * p_.gravity_nominal[1] - f[1] * p_.gravity_nominal[0]};
    double gf = g[0] * f[0] + g[1] * f[1] + g[2] * f[2];
    double gl = g[0] * lat[0] + g[1] * lat[1] + g[2] * lat[2];
    if (std::abs(gl) > std::abs(gf)) return Posture::LyingSide;
    return gf < 0 ? Posture::LyingFaceUp : Posture::LyingFaceDown;  // face up: forward axis points to the sky
  }
  if (s.tilt_deg > p_.upright_tilt_deg) return Posture::Unknown;  // transitional: no decision
  const double kl = s.q[LimbIndex::knee(Side::Left)], kr = s.q[LimbIndex::knee(Side::Right)];
  const double hl = s.q[LimbIndex::hipPitch(Side::Left)], hr = s.q[LimbIndex::hipPitch(Side::Right)];
  if (hl < p_.sit_hip_pitch_rad && hr < p_.sit_hip_pitch_rad) return Posture::Sitting;
  if (std::abs(kl - kr) > p_.one_leg_knee_diff_rad) return Posture::OneLeg;
  if (0.5 * (kl + kr) > p_.squat_knee_rad) return Posture::Squatting;
  return s.motion == Motion::Moving ? Posture::Walking : Posture::Standing;
}

bool StateEstimator::moving_step(double mean_leg_dq, bool was_moving, const PostureParams& p) {
  return was_moving ? mean_leg_dq > p.moving_off_fraction * p.moving_dq_rad_s : mean_leg_dq > p.moving_dq_rad_s;
}

const JohnnyState& StateEstimator::update(const Inputs& in, double dt) {
  estimate_core(in);
  update_posture(dt);
  publish();
  return st_;
}

void StateEstimator::estimate_core(const Inputs& in) {
  JohnnyState& s = st_;
  s.tick = in.tick;
  s.t = in.t;
  s.t_obs = in.t_obs;
  s.t_write = in.t_write;
  s.imu = in.imu;
  s.imu_fresh = in.imu.ok && in.imu.t > 0 && ns_to_s(in.t_obs - in.imu.t) < p_.imu_max_age_s;
  s.battery = in.battery;
  s.safety_flags = in.safety_flags;
  s.tilt_deg = in.tilt_deg;
  s.read_us = in.read_us;
  s.compute_us = in.compute_us;
  s.write_us = in.write_us;
  s.slow_us = in.slow_us;
  s.period_us = in.period_us;
  s.overruns = in.overruns;
  std::memset(s.active_skill.data(), 0, s.active_skill.size());
  std::memcpy(s.active_skill.data(), in.active_skill.data(), std::min(in.active_skill.size(), s.active_skill.size() - 1));

  // ---- joints + per-joint health edges
  s.faulty_joints = s.hot_joints = 0;
  bool leg_fault = false, arm_fault = false, hot = false;
  double leg_motion = 0;
  int legs = 0;
  for (int j = 0; j < kNumJoints; ++j) {
    const Joint* jt = in.joints ? (*in.joints)[j] : nullptr;
    if (!jt) continue;
    const Servo& sv = jt->servo();
    s.enabled[j] = jt->enabled();
    s.online[j] = jt->online();
    s.torque[j] = sv.torqueEnabled();
    s.q[j] = jt->online() ? jt->position() : 0.0;
    s.dq[j] = jt->velocity();
    s.target[j] = jt->target();
    s.load[j] = jt->load();
    s.temp_c[j] = static_cast<std::int16_t>(sv.temperature());
    s.slow_seq[j] = sv.slowSeq();
    s.slow_errors[j] = sv.slowErrors();
    s.servo_status[j] = static_cast<std::uint8_t>(sv.status());
    s.ticks[j] = static_cast<std::int16_t>(sv.presentTicks());
    s.goal_ticks[j] = static_cast<std::int16_t>(jt->targetTicks());
    s.servo_v[j] = static_cast<float>(sv.voltage());
    s.servo_a[j] = static_cast<float>(sv.current());
    if (sv.moving()) s.moving_joints |= 1u << j;
    else s.moving_joints &= ~(1u << j);
    if (!jt->enabled()) continue;
    bool fault = !sv.online() || sv.status() != 0;
    if (fault) {
      s.faulty_joints |= 1u << j;
      (is_leg_joint(j) ? leg_fault : arm_fault) = true;
    }
    bool is_hot = sv.temperature() >= p_.warn_temp_c;
    if (is_hot) {
      s.hot_joints |= 1u << j;
      hot = true;
    }
    char txt[64];
    // only report faults once the servo has been seen at least once or kept missing (avoids a startup burst)
    if (sv.hasReading() || sv.misses() >= Servo::kMissLimit) {
      switch (joint_fault_[j].update(fault)) {
        case EdgeTrigger::Edge::Rising:
          std::snprintf(txt, sizeof txt, "%s (id %d) %s", jt->name().c_str(), sv.id(),
                        sv.online() ? "status error" : "offline");
          raise(AlertType::ServoFault, is_leg_joint(j) ? Severity::Critical : Severity::Warning, txt, sv.status(), j,
                sv.id());
          break;
        case EdgeTrigger::Edge::Falling:
          std::snprintf(txt, sizeof txt, "%s (id %d) ok", jt->name().c_str(), sv.id());
          raise(AlertType::ServoRecovered, Severity::Info, txt, 0, j, sv.id());
          break;
        default: break;
      }
    }
    if (sv.slowErrors() > 0 && !slow_err_alerted_[j]) {  // once per joint: the count is in the state / CSV log
      slow_err_alerted_[j] = true;
      std::snprintf(txt, sizeof txt, "%s (id %d) slow read dropped: %d C vs %d C", jt->name().c_str(), sv.id(),
                    sv.lastRejectedTemp(), sv.temperature());
      raise(AlertType::Log, Severity::Info, txt, sv.lastRejectedTemp(), j, sv.id());
    }
    if (joint_hot_[j].update(is_hot) == EdgeTrigger::Edge::Rising) {
      std::snprintf(txt, sizeof txt, "%s (id %d) %d C", jt->name().c_str(), sv.id(), sv.temperature());
      raise(AlertType::ServoOverheat, Severity::Warning, txt, sv.temperature(), j, sv.id());
    }
    if (is_leg_joint(j) && jt->online()) {
      leg_motion += std::abs(jt->velocity());
      ++legs;
    }
  }

  // ---- IMU health edge
  switch (imu_fault_.update(!in.imu.ok || (in.safety_flags & kFlagImuStale))) {
    case EdgeTrigger::Edge::Rising: raise(AlertType::ImuFault, Severity::Critical, "IMU stale or failing"); break;
    case EdgeTrigger::Edge::Falling: raise(AlertType::ImuRecovered, Severity::Info, "IMU ok"); break;
    default: break;
  }

  // ---- motion (hysteresis: on above threshold, off below half)
  double mean_dq = legs ? leg_motion / legs : 0.0;
  bool moving = moving_step(mean_dq, moving_now_, p_);
  s.motion = moving ? Motion::Moving : Motion::Still;

  // ---- health
  bool fatal = leg_fault || !in.imu.ok || (in.safety_flags & (kFlagTorqueOff | kFlagBatteryCutoff | kFlagImuStale));
  bool degraded = arm_fault || hot || in.battery.low || (in.safety_flags & kFlagBatteryCritical);
  s.health = fatal ? Health::Fault : degraded ? Health::Degraded : Health::Ok;

  moving_now_ = moving;
}

void StateEstimator::update_posture(double dt) {
  JohnnyState& s = st_;
  const bool moving = moving_now_;
  // ---- posture with debounce (Fallen is immediate: it comes from the latched safety detector)
  Posture c = classify(s);
  if (c == Posture::Fallen || c == Posture::Falling) {  // fast events: no debounce
    candidate_ = c;
    candidate_time_ = p_.debounce_s;
  } else if (c != candidate_) {
    candidate_ = c;
    candidate_time_ = 0;
  } else {
    candidate_time_ += dt;
  }
  Posture prev = s.posture;
  if (candidate_ != prev && candidate_ != Posture::Unknown && candidate_time_ >= p_.debounce_s) {
    s.posture = candidate_;
    auto upright = [](Posture p) { return p == Posture::Standing || p == Posture::Walking; };
    auto down = [](Posture p) {
      return p == Posture::Fallen || p == Posture::LyingFaceUp || p == Posture::LyingFaceDown ||
             p == Posture::LyingSide || p == Posture::Sitting;
    };
    if (s.posture == Posture::Fallen) raise(AlertType::FellDown, Severity::Critical, "fell down", s.tilt_deg);
    if (s.posture == Posture::Sitting) raise(AlertType::Sitting, Severity::Info, "sitting");
    if (upright(s.posture) && (down(last_upright_) || down(prev)))
      raise(AlertType::StoodUp, Severity::Info, "stood up");
    if (down(s.posture)) last_upright_ = s.posture;
    if (upright(s.posture)) last_upright_ = s.posture;
  }
  // Walking / Stopped follow the motion edge while upright
  switch (moving_.update(moving)) {
    case EdgeTrigger::Edge::Rising:
      if (s.posture == Posture::Standing || s.posture == Posture::Walking) raise(AlertType::Walking, Severity::Info, "walking");
      break;
    case EdgeTrigger::Edge::Falling:
      if (s.posture == Posture::Standing || s.posture == Posture::Walking) raise(AlertType::Stopped, Severity::Info, "stopped");
      break;
    default: break;
  }

}

void StateEstimator::publish() { out_.store(st_); }

}  // namespace johnny
