#pragma once
// estimation/unexpected_contact, alert-only. Rules chosen on johnny-rl's loads dataset (rl/exports/loads, 2026-12-22):
//  * blocked arm: |q - target| > arm_err_rad AND |load| > arm_load for arm_err_s, arm joints only, and only while
//    the active source expects free arms (GuardProfile::arm_contact: scripted gestures / holds; off for policies,
//    which swing the arms, and sit / scoot / getup, whose hands push on the floor). Sim: 3/3 blocked swings caught
//    at (0.07 rad, 0.40, 0.1 s), 0 alerts on the free swing. Weak signal: re-tune on the robot (no backdrive damping).
//  * bump: tilt rate |gyro_xy| > bump_gyro_rad_s while still and upright. Sim: 0 alerts standing / squatting /
//    one-leg / free arm swing; catches only the largest pushes (2/17, >= 6 N) because the policy absorbs the rest.
// Not detectable from load / IMU (sim): walking into a wall (feet / knees touch first, indistinguishable from
// stepping; all 3 runs fell within 1 s). Needs odometry ("commanded vx, no progress") or a range sensor.
#include <array>
#include <cstdint>

#include "robot/johnny_state.h"

namespace johnny {

struct ContactParams {
  double arm_err_rad = 0.07, arm_load = 0.40, arm_err_s = 0.1;
  double bump_gyro_rad_s = 0.8;
  double cooldown_s = 2.0;  ///< one alert per kind per cooldown
};

class ContactDetector {
 public:
  enum Kind : std::uint8_t { kNone = 0, kBlocked = 1, kBump = 4 };
  ContactParams& params() { return p_; }
  void reset();
  /// Updates s.contact_joints / s.contact_kind; returns the kinds that should raise an alert this tick.
  std::uint8_t update(JohnnyState& s, double dt, bool check_arms = true);

 private:
  ContactParams p_;
  std::array<double, kNumJoints> err_time_{};
  double cool_[3] = {0, 0, 0};
};

}  // namespace johnny
