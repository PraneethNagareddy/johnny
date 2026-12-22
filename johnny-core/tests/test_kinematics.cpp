// FK golden (johnny-rl kinematics.json: 200 poses -> body poses, sole points, COM) + geometric foot contact vs the
// sim contact truth in posture.csv.
#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <sstream>

#include "kinematics/kinematics.h"

using namespace johnny;

namespace {
std::string kin_path() { return std::string(JOHNNY_RL_EXPORTS) + "/kinematics/kinematics.json"; }
}

TEST(Kinematics, MatchesMujocoGolden) {
  if (!std::filesystem::exists(kin_path())) GTEST_SKIP();
  Kinematics k = Kinematics::load(kin_path());
  std::ifstream f(kin_path());
  nlohmann::json j = nlohmann::json::parse(f);
  const double tol = j.at("tolerance_m");
  EXPECT_NEAR(k.total_mass(), j.at("total_mass").get<double>(), 1e-9);
  double worst_p = 0, worst_r = 0, worst_s = 0, worst_c = 0, us = 0;
  int n = 0;
  for (auto& g : j.at("golden")) {
    std::array<double, kNumJoints> q{};
    for (int i = 0; i < kNumJoints; ++i) q[i] = g.at("q").at(i);
    auto t0 = std::chrono::steady_clock::now();
    k.compute(q);
    us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    for (auto& [name, v] : g.at("bodies").items()) {
      int b = k.body_index(name);
      if (b < 0) continue;
      for (int a = 0; a < 3; ++a) worst_p = std::max(worst_p, std::abs(k.pos(b)[a] - v.at("pos").at(a).get<double>()));
      Mat3 R = quat_to_mat(Quat{v["quat_wxyz"][0], v["quat_wxyz"][1], v["quat_wxyz"][2], v["quat_wxyz"][3]});
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) worst_r = std::max(worst_r, std::abs(k.rot(b)[r][c] - R[r][c]));
    }
    for (int ft = 0; ft < 2; ++ft)
      for (int i = 0; i < 4; ++i)
        for (int a = 0; a < 3; ++a)
          worst_s = std::max(worst_s, std::abs(k.soles()[ft][i][a] - g.at("sole_points_base").at(ft).at(i).at(a).get<double>()));
    for (int a = 0; a < 3; ++a) worst_c = std::max(worst_c, std::abs(k.com()[a] - g.at("com_base").at(a).get<double>()));
    ++n;
  }
  std::printf("  FK: %d poses, body pos %.1e m, rot %.1e, sole %.1e m, COM %.1e m, %.1f us/pose\n", n, worst_p, worst_r,
              worst_s, worst_c, us / n);
  EXPECT_LT(worst_p, tol);
  EXPECT_LT(worst_r, 1e-6);
  EXPECT_LT(worst_s, tol);
  EXPECT_LT(worst_c, tol);
}

TEST(Kinematics, FootContactMatchesSimTruth) {
  const std::string csv = std::string(JOHNNY_RL_EXPORTS) + "/posture/posture.csv";
  if (!std::filesystem::exists(kin_path()) || !std::filesystem::exists(csv)) GTEST_SKIP();
  Kinematics k = Kinematics::load(kin_path());
  std::ifstream f(csv);
  std::string line;
  std::getline(f, line);
  std::vector<std::string> cols;
  {
    std::stringstream ss(line);
    std::string c;
    while (std::getline(ss, c, ',')) cols.push_back(c);
  }
  auto col = [&](const std::string& n) { return static_cast<int>(std::find(cols.begin(), cols.end(), n) - cols.begin()); };
  const int c_label = col("label"), c_g = col("grav_x"), c_cl = col("contact_l"), c_cr = col("contact_r");
  std::array<int, kNumJoints> c_q{};
  for (int j = 0; j < kNumJoints; ++j) c_q[j] = col("q_" + std::string(kMjcfJointNames[j]));
  std::map<std::string, std::array<int, 2>> acc;  // label -> {right, total}, both feet must match
  while (std::getline(f, line)) {
    std::vector<std::string> v;
    std::stringstream ss(line);
    std::string c;
    while (std::getline(ss, c, ',')) v.push_back(c);
    const std::string& lab = v[c_label];
    if (lab != "Standing" && lab != "Walking" && lab != "Squatting" && lab != "OneLeg") continue;  // feet on the ground
    std::array<double, kNumJoints> q{};
    for (int j = 0; j < kNumJoints; ++j) q[j] = std::stod(v[c_q[j]]);
    k.compute(q);
    Vec3 g{std::stod(v[c_g]), std::stod(v[c_g + 1]), std::stod(v[c_g + 2])};
    static FootContact prev;
    FootContact fc = foot_contact(k, g);
    FootContact tr = foot_contact_track(k, g, prev);
    prev = tr;
    bool ok = fc.left == (v[c_cl] == "1") && fc.right == (v[c_cr] == "1");
    acc[lab + " (hyst)"][0] += tr.left == (v[c_cl] == "1") && tr.right == (v[c_cr] == "1");
    acc[lab + " (hyst)"][1] += 1;
    acc[lab][0] += ok;
    acc[lab][1] += 1;
  }
  for (auto& [lab, a] : acc) {
    double pct = 100.0 * a[0] / a[1];
    std::printf("  foot contact %-10s %5d  %5.1f %%\n", lab.c_str(), a[1], pct);
    // geometry alone (no load sensing yet). Walking: sim contact flips within millimetres at touch-down / lift-off
    EXPECT_GE(pct, 95.0) << lab;
  }
}
