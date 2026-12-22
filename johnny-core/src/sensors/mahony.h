#pragma once
#include "sensors/vec.h"

namespace johnny {

/// 6-axis Mahony filter (gyro + accel), run in the BASE frame (inputs already rotated from the IMU mount).
/// Roll/pitch are drift-free; yaw drifts (no magnetometer). Accel correction is skipped while |a| is far from g
/// (impacts, pushes).
class Mahony {
 public:
  struct Params {
    double kp = 1.0;
    double ki = 0.02;
    double accel_gate = 0.15;  ///< use accel only if | |a|/g - 1 | < gate
  };
  Mahony() = default;
  explicit Mahony(Params p) : p_(p) {}

  /// Align roll/pitch to an accel reading (yaw = 0).
  void reset_from_accel(const Vec3& accel);
  void update(const Vec3& gyro, const Vec3& accel, double dt);

  const Quat& quat() const { return q_; }  ///< q_WB
  /// World -z expressed in the base frame: (0,0,-1) upright (matches the sim's gravity obs).
  Vec3 gravity_base() const;
  /// Heading of the base forward axis fwd_b, projected on the horizontal plane: atan2(f_y, f_x).
  double yaw(const Vec3& fwd_b) const;

 private:
  Params p_;
  Quat q_{1, 0, 0, 0};
  Vec3 ei_{0, 0, 0};
};

}  // namespace johnny
