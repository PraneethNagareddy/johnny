#include "kinematics/leg_odometry.h"

#include <cmath>

namespace johnny {
namespace {
Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
}  // namespace

void LegOdometry::reset() {
  stance_ = -1;
  valid_ = false;
  was_[0] = was_[1] = false;
  rejected_ = 0;
  v_fwd_ = v_left_ = x_ = y_ = 0;
}

void LegOdometry::update(const Kinematics& k, bool cl, bool cr, const Vec3& w, const Vec3& g, double yaw, double dt) {
  // each foot in contact on this tick and the last one gives a COM velocity; average them (double support)
  const bool now[2] = {cl, cr};
  const Vec3& com = k.com();
  Vec3 p[2];
  for (int f = 0; f < 2; ++f) {
    p[f] = {0, 0, 0};
    for (const Vec3& q : k.soles()[static_cast<std::size_t>(f)])
      for (int i = 0; i < 3; ++i) p[f][i] += q[i] / 4.0;
    for (int i = 0; i < 3; ++i) p[f][i] -= com[i];  // relative to the COM (see the header)
  }
  Vec3 v{0, 0, 0};
  int n = 0;
  for (int f = 0; f < 2; ++f) {
    if (now[f] && was_[f] && dt > 0) {
      const Vec3 wxp = cross(w, p[f]);
      for (int i = 0; i < 3; ++i) v[i] += -(p[f][i] - prev_f_[f][i]) / dt - wxp[i];
      ++n;
    }
    prev_f_[f] = p[f];
    was_[f] = now[f];
  }
  stance_ = cl && cr ? 2 : cl ? 0 : cr ? 1 : -1;
  if (n == 0 || (p_.single_support_only && stance_ == 2)) return;
  for (auto& c : v) c /= n;
  const double gn = std::sqrt(dot(g, g));
  if (gn < 1e-6) return;
  const Vec3 up{-g[0] / gn, -g[1] / gn, -g[2] / gn};
  Vec3 f = fwd_b_;
  const double fu = dot(f, up);
  for (int i = 0; i < 3; ++i) f[i] -= fu * up[i];
  const double fnorm = std::sqrt(dot(f, f));
  if (fnorm < 1e-6) return;
  for (auto& c : f) c /= fnorm;
  const Vec3 left = cross(up, f);
  const double vf = dot(v, f), vl = dot(v, left);  // horizontal components (f, left are horizontal)
  if (std::hypot(vf, vl) >= p_.max_speed) return;
  // contact-switch glitches (FK late on touchdown / lift-off by ~2 ticks) give short spikes: reject them, but never
  // for long (a real speed change must get through)
  if (valid_ && p_.outlier_m_s > 0 && std::hypot(vf - v_fwd_, vl - v_left_) > p_.outlier_m_s &&
      rejected_ < p_.outlier_max_ticks) {
    ++rejected_;
    return;
  }
  rejected_ = 0;
  const double a = 1.0 - std::exp(-dt / p_.tau_s);
  v_fwd_ += a * (vf - v_fwd_);
  v_left_ += a * (vl - v_left_);
  x_ += (vf * std::cos(yaw) - vl * std::sin(yaw)) * dt;
  y_ += (vf * std::sin(yaw) + vl * std::cos(yaw)) * dt;
  valid_ = true;
}

}  // namespace johnny
