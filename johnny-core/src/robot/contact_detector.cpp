#include "robot/contact_detector.h"

#include <algorithm>
#include <cmath>

#include "joints/joint_map.h"

namespace johnny {

void ContactDetector::reset() {
  err_time_.fill(0);
  cool_[0] = cool_[1] = cool_[2] = 0;
}

std::uint8_t ContactDetector::update(JohnnyState& s, double dt, bool check_arms) {
  s.contact_joints = 0;
  s.contact_kind = 0;
  for (int j = 0; j < kNumJoints; ++j) {
    if (!check_arms || is_leg_joint(j) || !s.enabled[j] || !s.online[j] || !s.torque[j]) {
      err_time_[j] = 0;
      continue;
    }
    if (std::abs(s.target[j] - s.q[j]) > p_.arm_err_rad && std::abs(s.load[j]) > p_.arm_load) err_time_[j] += dt;
    else err_time_[j] = 0;
    if (err_time_[j] >= p_.arm_err_s - 1e-9) {
      s.contact_joints |= 1u << j;
      s.contact_kind |= kBlocked;
    }
  }
  if (s.imu_fresh && s.motion == Motion::Still &&
      (s.posture == Posture::Standing || s.posture == Posture::Sitting || s.posture == Posture::Squatting ||
       s.posture == Posture::OneLeg)) {
    const Vec3& g = s.imu.gyro_b;
    if (std::hypot(g[0], g[1]) > p_.bump_gyro_rad_s) s.contact_kind |= kBump;
  }
  std::uint8_t fire = 0;
  for (int k : {0, 2}) {
    cool_[k] = std::max(0.0, cool_[k] - dt);
    if ((s.contact_kind & (1u << k)) && cool_[k] <= 0) {
      fire |= static_cast<std::uint8_t>(1u << k);
      cool_[k] = p_.cooldown_s;
    }
  }
  return fire;
}

}  // namespace johnny
