// Posture classifier vs johnny-rl's labelled sim data (rl/exports/posture/posture.csv: 10,367 samples, 9 labels).
// Instant classification (no debounce), motion hysteresis run along each labelled sequence as on the robot.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <numbers>
#include <sstream>

#include "robot/state_estimator.h"
#include "skills/skill.h"

using namespace johnny;

TEST(Posture, ClassifierMatchesLabelledSimData) {
  const std::string path = std::string(JOHNNY_RL_EXPORTS) + "/posture/posture.csv";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "no posture export";
  std::ifstream f(path);
  std::string line;
  std::getline(f, line);
  std::vector<std::string> cols;
  {
    std::stringstream ss(line);
    std::string c;
    while (std::getline(ss, c, ',')) cols.push_back(c);
  }
  auto col = [&](const std::string& n) {
    auto it = std::find(cols.begin(), cols.end(), n);
    if (it == cols.end()) throw std::runtime_error("posture.csv: no column " + n);
    return static_cast<int>(it - cols.begin());
  };
  const int c_seq = col("seq"), c_label = col("label"), c_g = col("grav_x"), c_w = col("gyro_x");
  std::array<int, kNumJoints> c_q{}, c_dq{};
  for (int j = 0; j < kNumJoints; ++j) {
    c_q[j] = col("q_" + std::string(kMjcfJointNames[j]));
    c_dq[j] = col("dq_" + std::string(kMjcfJointNames[j]));
  }
  StateEstimator est(nullptr);
  const PostureParams& P = est.params();
  std::map<std::string, std::map<std::string, int>> confusion;
  std::string last_seq;
  bool moving = false;
  while (std::getline(f, line)) {
    std::vector<std::string> v;
    std::stringstream ss(line);
    std::string c;
    while (std::getline(ss, c, ',')) v.push_back(c);
    if (v[c_seq] != last_seq) moving = false, last_seq = v[c_seq];
    JohnnyState s;
    s.imu.ok = true;
    for (int i = 0; i < 3; ++i) s.imu.gravity_b[i] = std::stod(v[c_g + i]), s.imu.gyro_b[i] = std::stod(v[c_w + i]);
    double leg = 0;
    for (int j = 0; j < kNumJoints; ++j) {
      s.q[j] = std::stod(v[c_q[j]]);
      s.dq[j] = std::stod(v[c_dq[j]]);
      if (is_leg_joint(j)) leg += std::abs(s.dq[j]);
    }
    moving = StateEstimator::moving_step(leg / 12.0, moving, P);
    s.motion = moving ? Motion::Moving : Motion::Still;
    // tilt as the safety layer computes it: angle between gravity_b and the nominal (0,0,-1)
    s.tilt_deg = std::acos(std::clamp(-s.imu.gravity_b[2], -1.0, 1.0)) * 180.0 / std::numbers::pi;
    confusion[v[c_label]][std::string(to_string(est.classify(s)))]++;
  }
  // per-class accuracy; Unknown counts as wrong. Targets: >= 95 % (PLAN.md M3), except Falling (a short transient
  // between upright and lying whose first samples are below 25 deg by definition) >= 80 %.
  int total = 0, right = 0;
  for (auto& [label, row] : confusion) {
    auto want = parse_posture(label);
    ASSERT_TRUE(want) << label;
    int n = 0;
    for (auto& [k, c] : row) n += c;
    int ok = row[std::string(to_string(*want))];
    total += n;
    right += ok;
    std::string detail;
    for (auto& [k, c] : row)
      if (c) detail += " " + k + ":" + std::to_string(c);
    std::printf("  %-14s %5d  acc %5.1f %%  |%s\n", label.c_str(), n, 100.0 * ok / n, detail.c_str());
    EXPECT_GE(100.0 * ok / n, *want == Posture::Falling ? 80.0 : 95.0) << label << ":" << detail;
  }
  std::printf("  overall %.2f %% of %d\n", 100.0 * right / total, total);
}
