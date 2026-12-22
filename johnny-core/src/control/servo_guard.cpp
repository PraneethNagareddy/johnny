#include "control/servo_guard.h"

#include <algorithm>
#include <cmath>

#include "joints/joint_map.h"

namespace johnny {

void ServoGuard::reset() {
  hot_alerted_.fill(false);
  seen_seq_.fill(0);
  over_n_.fill(0);
  ovl_alerted_.fill(false);
  ovl_time_.fill(0);
  ovl_cool_.fill(0);
  limp_ = eased_ = 0;
  n_ev_ = 0;
}

void ServoGuard::push(AlertType t, Severity s, int j, double v) {
  if (n_ev_ < kMaxEvents) ev_[n_ev_++] = {t, s, j, v};
}

std::uint32_t ServoGuard::temperature(const JohnnyState& s, std::array<double, kNumJoints>& work) {
  std::uint32_t f = 0;
  limp_ = 0;
  const int need = std::max(1, p_.confirm_reads);
  for (int j = 0; j < kNumJoints; ++j) {
    if (!s.enabled[j] || !s.online[j]) {
      over_n_[j] = 0;
      continue;
    }
    const int t = s.temp_c[j];
    if (s.slow_seq[j] != seen_seq_[j]) {  // a new slow-read sample for this joint
      seen_seq_[j] = s.slow_seq[j];
      over_n_[j] = t >= p_.limit_c ? std::min(over_n_[j] + 1, need) : 0;
      if (t < p_.limit_c - p_.hyst_c) hot_alerted_[j] = false;
    }
    if (over_n_[j] < need) continue;
    f |= kFlagServoHot;
    if (!hot_alerted_[j]) {
      hot_alerted_[j] = true;
      push(AlertType::ServoOverheat, Severity::Critical, j, t);
    }
    if (t >= p_.shutdown_c && !is_leg_joint(j)) {
      work[j] = s.q[j];
      limp_ |= 1u << j;
    }
  }
  return f;
}

std::uint32_t ServoGuard::overload(const JohnnyState& s, std::array<double, kNumJoints>& work, const GuardProfile& prof,
                                   double dt) {
  std::uint32_t f = 0;
  eased_ = 0;
  if (prof.overload == OverloadMode::Off) {
    ovl_time_.fill(0);
    return 0;
  }
  const bool act = prof.overload == OverloadMode::Ease;
  const double need = prof.overload_s > 0 ? prof.overload_s : p_.overload_s;
  for (int j = 0; j < kNumJoints; ++j) {
    if (!s.enabled[j] || !s.online[j] || !s.torque[j]) {
      ovl_time_[j] = 0;
      continue;
    }
    const double l = std::abs(s.load[j]);
    if (l >= p_.overload_frac) ovl_time_[j] += dt;
    else ovl_time_[j] = 0;
    ovl_cool_[j] = std::max(0.0, ovl_cool_[j] - dt);
    if (ovl_time_[j] >= need) {
      f |= kFlagServoOverload;
      if (!ovl_alerted_[j] && ovl_cool_[j] <= 0) {
        ovl_alerted_[j] = true;
        ovl_cool_[j] = p_.alert_cooldown_s;
        push(AlertType::ServoOverload, Severity::Warning, j, l);
      }
      if (act) {
        work[j] = std::clamp(work[j], s.q[j] - p_.backoff_rad, s.q[j] + p_.backoff_rad);
        eased_ |= 1u << j;
      }
    }
    if (l < p_.clear_frac) ovl_alerted_[j] = false;
  }
  return f;
}

}  // namespace johnny
