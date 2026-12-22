#pragma once
// Leg odometry from FK + foot contact: while a foot is in stance it is fixed in the world, so the base velocity is
//   v_com = -d(p)/dt - omega_b x p,  p = stance sole centroid - COM   (base frame, both from FK)
// i.e. the whole-robot COM velocity (not the base_link origin, which is off-centre and circles while turning)
// projected on the horizontal plane (gravity from the IMU) and low-passed. Gives forward / lateral speed along
// fwd_b / left_b, and a world x-y track using the IMU yaw. Slip, flight phases and FK errors make it approximate:
// it is meant for "commanded velocity but no progress" (walking into a wall, stuck feet), not for mapping.
#include "kinematics/kinematics.h"

namespace johnny {

struct LegOdomParams {
  double tau_s = 0.4;      ///< velocity low-pass (about one gait cycle)
  double max_speed = 1.0;  ///< m/s: larger single-tick values are stance switches / glitches, ignored
  bool single_support_only = false;  ///< skip double-support ticks (the contact switch is uncertain there)
  double outlier_m_s = 0.2;          ///< reject samples further than this from the filtered velocity (0 = off)
  int outlier_max_ticks = 10;        ///< ... but at most this many in a row (0.2 s), so real changes get through
};

class LegOdometry {
 public:
  explicit LegOdometry(Vec3 fwd_b = {0, -1, 0}) : fwd_b_(fwd_b) {}
  LegOdomParams& params() { return p_; }
  void reset();
  /// Call after Kinematics::compute(q). contact_l / contact_r from foot_contact(). yaw = IMU heading.
  void update(const Kinematics& k, bool contact_l, bool contact_r, const Vec3& gyro_b, const Vec3& gravity_b,
              double yaw, double dt);
  double forward() const { return v_fwd_; }  ///< m/s along fwd_b (filtered)
  double lateral() const { return v_left_; }  ///< m/s along left_b = up x fwd_b
  double x() const { return x_; }
  double y() const { return y_; }
  bool valid() const { return valid_; }
  int stance() const { return stance_; }  ///< 0 left, 1 right, 2 both, -1 none

 private:
  LegOdomParams p_;
  Vec3 fwd_b_;
  int stance_ = -1;
  Vec3 prev_f_[2]{};
  bool was_[2] = {false, false};
  int rejected_ = 0;
  bool valid_ = false;
  double v_fwd_ = 0, v_left_ = 0, x_ = 0, y_ = 0;
};

}  // namespace johnny
