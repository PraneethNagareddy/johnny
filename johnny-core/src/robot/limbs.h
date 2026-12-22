#pragma once
// Limb groupings. Accessors are named by PHYSICAL axis; the MJCF naming quirk stays inside:
//   MJCF "hip-yaw"  rotates about the forward axis  -> Hip::abduction()
//   MJCF "hip-roll" rotates about the vertical axis -> Hip::yaw()
#include <array>
#include <string_view>

#include "robot/joint.h"

namespace johnny {

enum class Side { Left, Right };
constexpr std::string_view to_string(Side s) { return s == Side::Left ? "left" : "right"; }

/// MJCF joint indices for each limb (johnny_e1.xml order).
struct LimbIndex {
  static constexpr int armRoll(Side s) { return s == Side::Right ? 0 : 3; }
  static constexpr int armPitch(Side s) { return s == Side::Right ? 1 : 4; }
  static constexpr int elbow(Side s) { return s == Side::Right ? 2 : 5; }
  static constexpr int base(Side s) { return s == Side::Left ? 6 : 12; }
  static constexpr int hipAbduction(Side s) { return base(s) + 0; }  // MJCF "<side>-hip-yaw"
  static constexpr int hipYaw(Side s) { return base(s) + 1; }        // MJCF "<side>-hip-roll"
  static constexpr int hipPitch(Side s) { return base(s) + 2; }
  static constexpr int knee(Side s) { return base(s) + 3; }
  static constexpr int anklePitch(Side s) { return base(s) + 4; }
  static constexpr int ankleRoll(Side s) { return base(s) + 5; }
};

/// One arm: arm-roll, arm-pitch, elbow.
class Hand {
 public:
  Hand(Side side, Joint& roll, Joint& pitch, Joint& elbow) : side_(side), j_{&roll, &pitch, &elbow} {}
  Side side() const { return side_; }
  Joint& roll() { return *j_[0]; }
  Joint& pitch() { return *j_[1]; }
  Joint& elbow() { return *j_[2]; }
  const std::array<Joint*, 3>& joints() const { return j_; }

 private:
  Side side_;
  std::array<Joint*, 3> j_;
};

/// The hip joints of one leg, by physical axis.
class Hip {
 public:
  Hip(Joint& abduction, Joint& yaw, Joint& pitch) : j_{&abduction, &yaw, &pitch} {}
  Joint& abduction() { return *j_[0]; }  ///< about the forward axis (MJCF "hip-yaw")
  Joint& yaw() { return *j_[1]; }        ///< about the vertical axis (MJCF "hip-roll")
  Joint& pitch() { return *j_[2]; }
  const std::array<Joint*, 3>& joints() const { return j_; }

 private:
  std::array<Joint*, 3> j_;
};

/// One leg: hip (3) + knee + ankle-pitch + ankle-roll.
class Leg {
 public:
  Leg(Side side, Hip hip, Joint& knee, Joint& anklePitch, Joint& ankleRoll)
      : side_(side), hip_(hip), knee_(&knee), ap_(&anklePitch), ar_(&ankleRoll) {}
  Side side() const { return side_; }
  Hip& hip() { return hip_; }
  Joint& knee() { return *knee_; }
  Joint& anklePitch() { return *ap_; }
  Joint& ankleRoll() { return *ar_; }
  /// MJCF order: abduction, yaw, pitch, knee, ankle-pitch, ankle-roll
  std::array<Joint*, 6> joints() {
    return {&hip_.abduction(), &hip_.yaw(), &hip_.pitch(), knee_, ap_, ar_};
  }

 private:
  Side side_;
  Hip hip_;
  Joint *knee_, *ap_, *ar_;
};

}  // namespace johnny
