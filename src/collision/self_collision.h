#pragma once
// SelfCollisionChecker: exact mesh self-collision of a TARGET pose, using MuJoCo's collision pipeline on
// johnny-rl's johnny_collision.xml (floor removed, 1040 excluded body pairs). Stateless: qpos = qpos0, the 18 joints
// set by name, mj_kinematics + mj_collision. Never mj_step. Contacts are reported per LINK pair (link of a body =
// nearest ancestor with a joint, or the root body), keeping the deepest contact of each pair.
// Built only with JOHNNY_MUJOCO (the MuJoCo C library); no allocation per check.
#include <array>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "joints/joint_map.h"

namespace johnny {

class SelfCollisionChecker {
 public:
  struct Hit {
    int link_a = -1, link_b = -1;  ///< MuJoCo body ids of the two links (link_a < link_b)
    double dist = 0;               ///< most negative contact distance of the pair (m; < 0 = penetration)
  };
  static std::unique_ptr<SelfCollisionChecker> load(const std::string& xml_path);
  ~SelfCollisionChecker();

  /// Returns the number of colliding link pairs with dist < -margin (margin >= 0 tolerates touching).
  int check(const std::array<double, kNumJoints>& q, double margin = 0.0);
  const std::vector<Hit>& hits() const { return hits_; }
  double min_dist() const { return min_dist_; }
  std::string_view link_name(int body) const;
  std::string describe() const;  ///< "a|b -6.1mm, ..."

 private:
  SelfCollisionChecker() = default;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::vector<Hit> hits_;
  double min_dist_ = 0;
};

}  // namespace johnny
