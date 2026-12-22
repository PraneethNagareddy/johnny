#pragma once
// Forward kinematics of Johnny from johnny-rl's kinematics.json (format johnny-kinematics/1, exported from the MJCF).
// MuJoCo convention: child = parent * T(pos) * R(quat); a hinge rotates about its axis through the anchor (body frame).
// All outputs are in the base_link frame. compute() does no allocation (buffers sized at load). Reference:
// johnny-rl/rl/verify_kinematics.py. Used for foot contact (sole heights along gravity) and the COM.
#include <array>
#include <string>
#include <vector>

#include "joints/joint_map.h"
#include "sensors/vec.h"

namespace johnny {

class Kinematics {
 public:
  struct Body {
    std::string name;
    int parent = -1;  ///< index into bodies(); -1 = base_link
    Vec3 pos{};
    Mat3 rot{};       ///< from quat_wxyz
    double mass = 0;
    Vec3 com{};       ///< body frame
    int joint = -1;   ///< MJCF joint index, or -1
    Vec3 axis{}, anchor{};
  };
  struct Foot {
    int body = -1;
    std::array<Vec3, 4> sole{};  ///< sole corner points in the foot frame
  };

  static Kinematics load(const std::string& path);
  void compute(const std::array<double, kNumJoints>& q);

  int body_index(std::string_view name) const;  ///< -1 if unknown
  const std::vector<Body>& bodies() const { return bodies_; }
  const Vec3& pos(int b) const { return p_[b]; }
  const Mat3& rot(int b) const { return R_[b]; }
  const Vec3& com() const { return com_; }        ///< whole-robot COM, base frame
  double total_mass() const { return mass_; }
  /// Sole corner points of the left (0) and right (1) foot, base frame (after compute()).
  const std::array<std::array<Vec3, 4>, 2>& soles() const { return soles_; }

 private:
  std::vector<Body> bodies_;     ///< topological order (parents first)
  std::vector<Vec3> p_;
  std::vector<Mat3> R_;
  std::array<Foot, 2> feet_{};
  std::array<std::array<Vec3, 4>, 2> soles_{};
  Vec3 com_{};
  double mass_ = 0;
};

/// Foot contact from geometry: the sole heights along gravity. The lowest sole point of the robot is the ground;
/// a foot is in contact if its lowest point is within `contact_m` of it. Confidence grows with the height gap.
struct FootContact {
  bool left = false, right = false;
  double height_l = 0, height_r = 0;  ///< lowest sole point above the lowest point of either foot (m)
  double confidence = 0;              ///< 0..1: |height gap| / gap_full_m (both-feet contact: 1 when level)
};
struct FootContactParams {
  double contact_m = 0.002;   ///< lowest point within this of the ground -> contact (sim walking lifts ~2 cm; 2 mm: 98.4 %)
  double release_m = 0.003;   ///< hysteresis: a foot in contact is released only above this (foot_contact_track)
  double gap_full_m = 0.01;   ///< height gap at which a single-support decision is fully confident
};
FootContact foot_contact(const Kinematics& k, const Vec3& gravity_b, const FootContactParams& p = {});
/// The same with hysteresis against the previous decision (touch down < contact_m, lift off > release_m).
FootContact foot_contact_track(const Kinematics& k, const Vec3& gravity_b, const FootContact& prev,
                               const FootContactParams& p = {});

}  // namespace johnny
