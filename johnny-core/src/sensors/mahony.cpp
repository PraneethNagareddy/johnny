#include "sensors/mahony.h"

#include <cmath>

namespace johnny {
namespace {
constexpr double kG = 9.80665;
}

void Mahony::reset_from_accel(const Vec3& a) {
  double n = norm(a);
  if (n < 1e-6) return;
  // accel at rest points along world +z in the base frame (specific force)
  double roll = std::atan2(a[1], a[2]);
  double pitch = std::atan2(-a[0], std::sqrt(a[1] * a[1] + a[2] * a[2]));
  double cr = std::cos(roll / 2), sr = std::sin(roll / 2), cp = std::cos(pitch / 2), sp = std::sin(pitch / 2);
  q_ = {cr * cp, sr * cp, cr * sp, -sr * sp};
  ei_ = {0, 0, 0};
}

void Mahony::update(const Vec3& g, const Vec3& a, double dt) {
  double w = q_[0], x = q_[1], y = q_[2], z = q_[3];
  double gx = g[0], gy = g[1], gz = g[2];
  double n = norm(a);
  if (n > 1e-6 && std::abs(n / kG - 1.0) < p_.accel_gate) {
    double ax = a[0] / n, ay = a[1] / n, az = a[2] / n;
    // estimated direction of world up in the base frame
    double vx = 2 * (x * z - w * y), vy = 2 * (w * x + y * z), vz = w * w - x * x - y * y + z * z;
    double ex = ay * vz - az * vy, ey = az * vx - ax * vz, ez = ax * vy - ay * vx;
    ei_[0] += ex * dt;
    ei_[1] += ey * dt;
    ei_[2] += ez * dt;
    gx += p_.kp * ex + p_.ki * ei_[0];
    gy += p_.kp * ey + p_.ki * ei_[1];
    gz += p_.kp * ez + p_.ki * ei_[2];
  }
  double h = 0.5 * dt;
  double nw = w + (-x * gx - y * gy - z * gz) * h;
  double nx = x + (w * gx + y * gz - z * gy) * h;
  double ny = y + (w * gy - x * gz + z * gx) * h;
  double nz = z + (w * gz + x * gy - y * gx) * h;
  double qn = std::sqrt(nw * nw + nx * nx + ny * ny + nz * nz);
  q_ = {nw / qn, nx / qn, ny / qn, nz / qn};
}

Vec3 Mahony::gravity_base() const {
  Mat3 r = quat_to_mat(q_);  // body -> world; gravity_b = R^T (0,0,-1) = -(third row of R)
  return {-r[2][0], -r[2][1], -r[2][2]};
}

double Mahony::yaw(const Vec3& fwd_b) const {
  Vec3 f = quat_to_mat(q_) * fwd_b;
  return std::atan2(f[1], f[0]);
}

}  // namespace johnny
