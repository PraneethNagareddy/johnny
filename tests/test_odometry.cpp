// Leg odometry on johnny-rl's loads.csv: mean forward / lateral speed per commanded omni velocity, and the speed
// collapse when walking into a wall. Gravity from the low-passed accelerometer, contact from FK (as on the robot).
#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>

#include "kinematics/leg_odometry.h"

using namespace johnny;

namespace {
std::vector<std::string> split_csv(const std::string& line) {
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
struct OdomRun {
  std::string scenario;
  double sum_f = 0, sum_l = 0, tru_f = 0, tru_l = 0;
  int n = 0;
  double px = 0, py = 0;
  bool have_p = false;
  std::vector<double> fwd;  // per sample (after warm-up)
  std::vector<std::string> labels;
};
}  // namespace

TEST(LegOdometry, MatchesCommandedOmniVelocities) {
  const std::string csv = std::string(JOHNNY_RL_EXPORTS) + "/loads/loads.csv";
  const std::string kin = std::string(JOHNNY_RL_EXPORTS) + "/kinematics/kinematics.json";
  if (!std::filesystem::exists(csv) || !std::filesystem::exists(kin)) GTEST_SKIP();
  Kinematics k = Kinematics::load(kin);
  std::ifstream f(csv);
  std::string line;
  std::getline(f, line);
  const auto hdr = split_csv(line);
  auto col = [&](const std::string& n) {
    for (std::size_t i = 0; i < hdr.size(); ++i)
      if (hdr[i] == n) return static_cast<int>(i);
    return -1;
  };
  const int c_sc = col("scenario"), c_lab = col("label"), c_t = col("t"), c_q = col("q_right-arm-roll");
  const int c_a = col("acc_x"), c_g = col("gyro_x"), c_cx = col("com_x_w"), c_yaw = col("yaw_w");
  const int c_fl = col("foot_contact_l");
  ASSERT_TRUE(c_cx >= 0 && c_yaw >= 0 && c_fl >= 0) << "loads.csv without truth columns: regenerate in johnny-rl";
  const bool truth_contact = std::getenv("ODOM_TRUTH_CONTACT") != nullptr;
  ASSERT_TRUE(c_a >= 0 && c_g >= 0 && c_q >= 0) << "columns";
  std::vector<OdomRun> runs;
  LegOdometry odo;
  FootContact prev_c;
  Vec3 grav{0, 0, -1};
  double prev_t = 1e9, yaw = 0;
  int warm = 0;
  while (std::getline(f, line)) {
    const auto v = split_csv(line);
    const double t = std::stod(v[c_t]);
    if (runs.empty() || v[c_sc] != runs.back().scenario || t < prev_t) {
      runs.push_back({v[c_sc]});
      odo.reset();
      prev_c = {};
      warm = 0;
      yaw = 0;
      grav = {0, 0, -1};
    }
    prev_t = t;
    std::array<double, kNumJoints> q{};
    for (int j = 0; j < kNumJoints; ++j) q[j] = std::stod(v[c_q + j]);
    const Vec3 acc{std::stod(v[c_a]), std::stod(v[c_a + 1]), std::stod(v[c_a + 2])};
    const Vec3 w{std::stod(v[c_g]), std::stod(v[c_g + 1]), std::stod(v[c_g + 2])};
    // gravity direction = -specific force, low-passed (the robot uses the Mahony estimate instead)
    const double an = std::sqrt(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]);
    for (int i = 0; i < 3; ++i) grav[i] += 0.2 * (-acc[i] / std::max(an, 1e-6) - grav[i]);
    k.compute(q);
    FootContact c = foot_contact_track(k, grav, prev_c);
    prev_c = c;
    if (truth_contact) c.left = std::stod(v[c_fl]) > 0.5, c.right = std::stod(v[c_fl + 1]) > 0.5;
    odo.update(k, c.left, c.right, w, grav, yaw, 0.02);
    // truth: COM velocity in the heading frame
    const double cx = std::stod(v[c_cx]), cy = std::stod(v[c_cx + 1]), hy = std::stod(v[c_yaw]);
    double tf = 0, tl = 0;
    OdomRun& run = runs.back();
    if (run.have_p) {
      const double vx = (cx - run.px) / 0.02, vy = (cy - run.py) / 0.02;
      tf = vx * std::cos(hy) + vy * std::sin(hy);
      tl = -vx * std::sin(hy) + vy * std::cos(hy);
    }
    run.px = cx, run.py = cy, run.have_p = true;
    if (++warm > 75) {  // 1.5 s: the policy reaches the commanded speed
      runs.back().sum_f += odo.forward();
      runs.back().sum_l += odo.lateral();
      runs.back().tru_f += tf;
      runs.back().tru_l += tl;
      runs.back().n++;
      runs.back().fwd.push_back(odo.forward());
      runs.back().labels.push_back(v[c_lab]);
    }
  }
  std::map<std::string, std::pair<double, double>> mean, truth;
  for (auto& r : runs) {
    if (!r.n) continue;
    mean[r.scenario] = {r.sum_f / r.n, r.sum_l / r.n};
    truth[r.scenario] = {r.tru_f / r.n, r.tru_l / r.n};
  }
  for (auto& [s, m] : mean)
    std::printf("  [odom] %-24s fwd %+.3f (truth %+.3f)  lat %+.3f (truth %+.3f) m/s\n", s.c_str(), m.first,
                truth[s].first, m.second, truth[s].second);
  // Against the COM truth (johnny-rl, heading frame). With truth contact the error is ~0.002 m/s: what is left
  // comes from FK touchdown / lift-off decisions being ~2 ticks late (ODOM_TRUTH_CONTACT=1 to compare).
  for (const char* sc : {"omni (0, 0, 0)", "omni (0.15, 0, 0)", "omni (0.2, 0, 0)", "omni (-0.12, 0, 0)",
                         "omni (0, 0, 0.5)", "omni (0, 0.06, 0)", "omni (0.12, 0, 0.3)", "run 0.3", "squat", "oneleg"}) {
    EXPECT_NEAR(mean[sc].first, truth[sc].first, 0.025) << sc << " forward";
    EXPECT_NEAR(mean[sc].second, truth[sc].second, 0.02) << sc << " lateral";
  }
  // wall: before contact ~0.15 m/s, then the speed collapses
  for (auto& r : runs) {
    if (r.scenario != "walk_into_wall") continue;
    double before = 0, after = 0;
    int nb = 0, na = 0, first = -1;
    for (std::size_t i = 0; i < r.fwd.size(); ++i)
      if (r.labels[i] == "wall_contact" && first < 0) first = static_cast<int>(i);
    if (first < 0) continue;
    for (int i = std::max(0, first - 50); i < first; ++i) before += r.fwd[i], ++nb;
    for (int i = first; i < std::min<int>(first + 25, static_cast<int>(r.fwd.size())); ++i) after += r.fwd[i], ++na;
    std::printf("  [odom] wall run: fwd %.3f before contact, %.3f in the 0.5 s after\n", before / nb, after / na);
  }
}
