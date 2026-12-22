// estimation/unexpected_contact: rules, gating, and a replay of johnny-rl's loads dataset.
#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

#include "robot/contact_detector.h"

using namespace johnny;

namespace {
JohnnyState still() {
  JohnnyState s;
  for (int j = 0; j < kNumJoints; ++j) s.enabled[j] = s.online[j] = s.torque[j] = true;
  s.imu_fresh = true;
  s.imu.accel_b = {0, 0, 9.80665};
  s.posture = Posture::Standing;
  s.motion = Motion::Still;
  return s;
}
std::vector<std::string> split_csv(const std::string& line) {  // quoted fields may contain commas
  std::vector<std::string> v;
  std::string cur;
  bool q = false;
  for (char ch : line) {
    if (ch == '"') q = !q;
    else if (ch == ',' && !q) v.push_back(cur), cur.clear();
    else cur += ch;
  }
  v.push_back(cur);
  return v;
}
}  // namespace

TEST(Contact, BlockedArmNeedsErrorAndLoadAndFreeArms) {
  ContactDetector d;
  JohnnyState s = still();
  s.target[1] = 0.1;  // error 0.1 rad but no load: lag, not contact
  for (int i = 0; i < 20; ++i) EXPECT_EQ(d.update(s, 0.02), 0);
  s.load[1] = 0.5;
  EXPECT_EQ(d.update(s, 0.02), 0);
  EXPECT_EQ(d.update(s, 0.02), 0);
  EXPECT_EQ(d.update(s, 0.02), 0);
  EXPECT_EQ(d.update(s, 0.02), 0);
  EXPECT_EQ(d.update(s, 0.02), ContactDetector::kBlocked);  // 0.1 s
  EXPECT_EQ(s.contact_joints, 1u << 1);
  EXPECT_EQ(d.update(s, 0.02), 0);  // cooldown
  ContactDetector g;  // the source expects arm contact (sit / policy): not checked
  for (int i = 0; i < 20; ++i) EXPECT_EQ(g.update(s, 0.02, false), 0);
  ContactDetector l;  // legs are never checked
  JohnnyState t = still();
  t.target[9] = 0.5;
  t.load[9] = 0.9;
  for (int i = 0; i < 30; ++i) EXPECT_EQ(l.update(t, 0.02), 0);
}

TEST(Contact, BumpIsTiltRateWhileStill) {
  ContactDetector d;
  JohnnyState s = still();
  s.imu.gyro_b = {0.9, 0.2, 0};
  EXPECT_EQ(d.update(s, 0.02), ContactDetector::kBump);
  ContactDetector w;
  s.motion = Motion::Moving;  // walking sways at 1+ rad/s
  EXPECT_EQ(w.update(s, 0.02), 0);
  s.motion = Motion::Still;
  s.imu.gyro_b = {0, 0, 2.0};  // yaw rate is not a bump
  EXPECT_EQ(w.update(s, 0.02), 0);
}

// johnny-rl rl/exports/loads/loads.csv (MuJoCo, 50 Hz). Blocked check only where the arms are scripted and free
// (arm_free / arm_blocked); bump check where the robot stands still. Policy / sit / scoot / getup run with
// check_arms = false (their GuardProfile).
TEST(Contact, ReplayLoadsDataset) {
  const std::string path = std::string(JOHNNY_RL_EXPORTS) + "/loads/loads.csv";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << path;
  std::ifstream f(path);
  std::string line;
  std::getline(f, line);
  const std::vector<std::string> hdr = split_csv(line);
  auto col = [&](const std::string& n) {
    for (std::size_t i = 0; i < hdr.size(); ++i)
      if (hdr[i] == n) return static_cast<int>(i);
    return -1;
  };
  const int c_sc = col("scenario"), c_lab = col("label"), c_t = col("t"), c_gx = col("gyro_x");
  const int c_q = col("q_right-arm-roll"), c_qt = col("qt_right-arm-roll"), c_l = col("load_right-arm-roll");
  ASSERT_TRUE(c_sc >= 0 && c_q >= 0 && c_qt >= 0 && c_l >= 0 && c_gx >= 0);
  ContactDetector d;
  std::string prev_sc;
  double prev_t = 1e9;
  std::map<std::string, int> fired_normal, fired_label;
  int blocked_eps = 0, blocked_caught = 0;
  bool has_label = false, caught = false;  // per run (the time resets between runs)
  auto close_run = [&] {
    if (has_label) ++blocked_eps, blocked_caught += caught;
    has_label = caught = false;
  };
  while (std::getline(f, line)) {
    const std::vector<std::string> v = split_csv(line);
    const std::string sc = v[c_sc], lab = v[c_lab];
    const double t = std::stod(v[c_t]);
    if (sc != prev_sc || t < prev_t) d.reset(), close_run();
    prev_sc = sc, prev_t = t;
    JohnnyState s = still();
    for (int j = 0; j < kNumJoints; ++j) {
      s.q[j] = std::stod(v[c_q + j]);
      s.target[j] = std::stod(v[c_qt + j]);
      s.load[j] = std::stod(v[c_l + j]);
    }
    s.imu.gyro_b = {std::stod(v[c_gx]), std::stod(v[c_gx + 1]), std::stod(v[c_gx + 2])};
    const bool arms_scripted = sc == "arm_free" || sc == "arm_blocked";
    const bool standing_still = arms_scripted || sc == "bump" || sc == "omni (0, 0, 0)" || sc == "squat" || sc == "oneleg";
    s.motion = standing_still ? Motion::Still : Motion::Moving;
    const std::uint8_t fire = d.update(s, 0.02, arms_scripted);
    if (lab == "arm_blocked") has_label = true;
    if (has_label && (fire & ContactDetector::kBlocked)) caught = true;
    if (fire) (lab == "normal" ? fired_normal : fired_label)[sc + "/" + std::to_string(fire)]++;
  }
  close_run();
  for (auto& [k, n] : fired_normal) std::printf("  [loads] alert on normal  %-28s %d\n", k.c_str(), n);
  for (auto& [k, n] : fired_label) std::printf("  [loads] alert on labelled %-28s %d\n", k.c_str(), n);
  std::printf("  [loads] blocked-arm episodes caught %d / %d\n", blocked_caught, blocked_eps);
  EXPECT_EQ(blocked_eps, 3);
  EXPECT_EQ(blocked_caught, blocked_eps);
  EXPECT_EQ(fired_normal.count("arm_free/1"), 0u);        // no blocked alert on the free swing
  EXPECT_EQ(fired_normal.count("omni (0, 0, 0)/4"), 0u);  // no bump alert standing still
  EXPECT_EQ(fired_normal.count("squat/4"), 0u);
  EXPECT_EQ(fired_normal.count("oneleg/4"), 0u);
}
