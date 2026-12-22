#include "kinematics/kinematics.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace johnny {
namespace {
Mat3 mul(const Mat3& a, const Mat3& b) {
  Mat3 r{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
  return r;
}
Vec3 add(const Vec3& a, const Vec3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Mat3 axis_angle(const Vec3& axis, double t) {
  double n = norm(axis);
  Vec3 a{axis[0] / n, axis[1] / n, axis[2] / n};
  double c = std::cos(t), s = std::sin(t), v = 1 - c;
  return Mat3{{{c + a[0] * a[0] * v, a[0] * a[1] * v - a[2] * s, a[0] * a[2] * v + a[1] * s},
               {a[1] * a[0] * v + a[2] * s, c + a[1] * a[1] * v, a[1] * a[2] * v - a[0] * s},
               {a[2] * a[0] * v - a[1] * s, a[2] * a[1] * v + a[0] * s, c + a[2] * a[2] * v}}};
}
Vec3 vec(const nlohmann::json& j) { return {j.at(0).get<double>(), j.at(1).get<double>(), j.at(2).get<double>()}; }
}  // namespace

Kinematics Kinematics::load(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  nlohmann::json j = nlohmann::json::parse(f);
  if (j.value("format", "") != "johnny-kinematics/1") throw std::runtime_error(path + ": not johnny-kinematics/1");
  const std::string base = j.at("base_body");
  // keep only bodies whose parent chain reaches base_link, in topological order
  std::map<std::string, nlohmann::json> by;
  for (auto& b : j.at("bodies")) by[b.at("name")] = b;
  Kinematics k;
  std::map<std::string, int> idx;
  std::function<int(const std::string&)> place = [&](const std::string& n) -> int {
    if (n == base) return -1;
    if (auto it = idx.find(n); it != idx.end()) return it->second;
    auto it = by.find(n);
    if (it == by.end() || it->second.at("parent").is_null()) return -2;
    int parent = place(it->second.at("parent").get<std::string>());
    if (parent == -2) return -2;
    const auto& b = it->second;
    Body body;
    body.name = n;
    body.parent = parent;
    body.pos = vec(b.at("pos"));
    auto qq = b.at("quat_wxyz");
    body.rot = quat_to_mat(Quat{qq[0], qq[1], qq[2], qq[3]});
    body.mass = b.value("mass", 0.0);
    body.com = vec(b.at("com"));
    if (!b.at("joint").is_null()) {
      const auto& jt = b.at("joint");
      body.joint = mjcf_index(jt.at("name").get<std::string>());
      if (body.joint < 0) throw std::runtime_error(path + ": unknown joint " + jt.at("name").get<std::string>());
      body.axis = vec(jt.at("axis"));
      body.anchor = vec(jt.at("anchor"));
    }
    int id = static_cast<int>(k.bodies_.size());
    k.bodies_.push_back(body);
    idx[n] = id;
    return id;
  };
  // base_link itself is a body (mass + com) with identity pose
  {
    const auto& b = by.at(base);
    Body body;
    body.name = base;
    body.parent = -1;
    body.rot = quat_to_mat(Quat{1, 0, 0, 0});
    body.mass = b.value("mass", 0.0);
    body.com = vec(b.at("com"));
    k.bodies_.push_back(body);
    idx[base] = 0;
  }
  for (auto& b : j.at("bodies")) place(b.at("name").get<std::string>());
  k.p_.resize(k.bodies_.size());
  k.R_.resize(k.bodies_.size());
  for (auto& b : k.bodies_) k.mass_ += b.mass;
  int fi = 0;
  for (auto& ft : j.at("feet")) {
    if (fi >= 2) break;
    std::string bn = ft.at("body");
    k.feet_[fi].body = k.body_index(bn);
    if (k.feet_[fi].body < 0) throw std::runtime_error(path + ": foot body " + bn + " not reachable");
    for (int i = 0; i < 4; ++i) k.feet_[fi].sole[i] = vec(ft.at("sole_points_foot_frame").at(i));
    ++fi;
  }
  if (fi != 2) throw std::runtime_error(path + ": need 2 feet (left, right)");
  if (k.bodies_[k.feet_[0].body].name.find("left") == std::string::npos) std::swap(k.feet_[0], k.feet_[1]);
  return k;
}

int Kinematics::body_index(std::string_view n) const {
  for (std::size_t i = 0; i < bodies_.size(); ++i)
    if (bodies_[i].name == n) return static_cast<int>(i);
  return -1;
}

void Kinematics::compute(const std::array<double, kNumJoints>& q) {
  Vec3 num{0, 0, 0};
  for (std::size_t i = 0; i < bodies_.size(); ++i) {
    const Body& b = bodies_[i];
    if (i == 0) {
      p_[0] = {0, 0, 0};
      R_[0] = b.rot;
    } else {
      const Vec3& pp = b.parent < 0 ? p_[0] : p_[b.parent];
      const Mat3& Rp = b.parent < 0 ? R_[0] : R_[b.parent];
      Vec3 p = add(pp, Rp * b.pos);
      Mat3 R = mul(Rp, b.rot);
      if (b.joint >= 0) {
        Mat3 Rj = axis_angle(b.axis, q[b.joint]);
        p = add(p, R * sub(b.anchor, Rj * b.anchor));
        R = mul(R, Rj);
      }
      p_[i] = p;
      R_[i] = R;
    }
    Vec3 c = add(p_[i], R_[i] * b.com);
    for (int a = 0; a < 3; ++a) num[a] += b.mass * c[a];
  }
  for (int a = 0; a < 3; ++a) com_[a] = num[a] / mass_;
  for (int f = 0; f < 2; ++f)
    for (int i = 0; i < 4; ++i) soles_[f][i] = add(p_[feet_[f].body], R_[feet_[f].body] * feet_[f].sole[i]);
}

FootContact foot_contact(const Kinematics& k, const Vec3& g, const FootContactParams& P) {
  // depth along gravity (gravity_b points down): larger = lower
  double n = norm(g);
  Vec3 d{g[0] / n, g[1] / n, g[2] / n};
  std::array<double, 2> low{-1e9, -1e9};
  for (int f = 0; f < 2; ++f)
    for (auto& p : k.soles()[f]) low[f] = std::max(low[f], p[0] * d[0] + p[1] * d[1] + p[2] * d[2]);
  const double ground = std::max(low[0], low[1]);
  FootContact c;
  c.height_l = ground - low[0];
  c.height_r = ground - low[1];
  c.left = c.height_l <= P.contact_m;
  c.right = c.height_r <= P.contact_m;
  const double gap = std::abs(c.height_l - c.height_r);
  c.confidence = (c.left && c.right) ? std::clamp(1.0 - gap / P.contact_m, 0.0, 1.0)
                                     : std::clamp(gap / P.gap_full_m, 0.0, 1.0);
  return c;
}

FootContact foot_contact_track(const Kinematics& k, const Vec3& g, const FootContact& prev, const FootContactParams& P) {
  FootContact c = foot_contact(k, g, P);
  if (prev.left && !c.left && c.height_l <= P.release_m) c.left = true;
  if (prev.right && !c.right && c.height_r <= P.release_m) c.right = true;
  return c;
}

}  // namespace johnny
