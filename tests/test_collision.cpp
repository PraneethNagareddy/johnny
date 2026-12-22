// Golden test of SelfCollisionChecker against johnny-rl's MuJoCo reference (collision_golden.json:
// 2002 random + 2074 policy poses -> colliding link pairs + depth).
#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <set>

#include "collision/self_collision.h"

using namespace johnny;

TEST(SelfCollision, MatchesMujocoGolden) {
  const std::string dir = std::string(JOHNNY_RL_EXPORTS) + "/collision";
  if (!std::filesystem::exists(dir + "/collision_golden.json")) GTEST_SKIP() << "no collision export";
  auto chk = SelfCollisionChecker::load(dir + "/johnny_collision.xml");
  std::ifstream f(dir + "/collision_golden.json");
  nlohmann::json g = nlohmann::json::parse(f);
  int n = 0, pair_mismatch = 0, with_hit = 0;
  double worst_depth = 0;
  double total_us = 0;
  for (auto& row : g.at("golden")) {
    std::array<double, kNumJoints> q{};
    for (int j = 0; j < kNumJoints; ++j) q[j] = row.at("q").at(j);
    auto t0 = std::chrono::steady_clock::now();
    chk->check(q);
    total_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    std::map<std::pair<std::string, std::string>, double> want, got;
    for (auto& h : row.at("hits")) {
      std::string a = h[0], b = h[1];
      if (a > b) std::swap(a, b);
      want[{a, b}] = h[2];
    }
    for (auto& h : chk->hits()) {
      std::string a(chk->link_name(h.link_a)), b(chk->link_name(h.link_b));
      if (a > b) std::swap(a, b);
      got[{a, b}] = h.dist;
    }
    with_hit += !want.empty();
    bool same = want.size() == got.size();
    for (auto& [k, v] : want) {
      auto it = got.find(k);
      if (it == got.end()) {
        same = false;
        continue;
      }
      worst_depth = std::max(worst_depth, std::abs(it->second - v));
    }
    if (!same && pair_mismatch++ < 3) {
      std::string w, gg;
      for (auto& [k, v] : want) w += k.first + "|" + k.second + " ";
      for (auto& [k, v] : got) gg += k.first + "|" + k.second + " ";
      ADD_FAILURE() << row.at("kind") << " pose " << n << ": want {" << w << "} got {" << gg << "}";
    }
    ++n;
  }
  std::printf("  collision: %d poses (%d with hits), pair mismatches %d, worst depth diff %.2e m, %.1f us/check\n", n,
              with_hit, pair_mismatch, worst_depth, total_us / n);
  EXPECT_EQ(pair_mismatch, 0);
  EXPECT_LT(worst_depth, 5e-4);  // pairs are exact; depth differs by <0.2 mm (deepest-contact definition, asked johnny-rl)
}

// ---- the safety.self_collision stage inside the control loop
#include "control/control_loop.h"

namespace {
/// Scripted (or learned) source that walks every joint toward a goal pose at the safety rate limit.
class GoToSource final : public TargetSource {
 public:
  GoToSource(JointTargets goal, bool learned) : goal_(goal), learned_(learned) {}
  std::string_view name() const override { return learned_ ? "goto_policy" : "goto"; }
  bool learned() const override { return learned_; }
  void enter(Robot& r, const JohnnyState& s) override {
    JointMask m{};
    for (int j = 0; j < kNumJoints; ++j) m[j] = s.online[j];
    r.jointBus().setTorque(true, m);
  }
  void step(const JohnnyState& s, const Command&, JointTargets& desired, JointMask& drive) override {
    desired = goal_;
    for (int j = 0; j < kNumJoints; ++j) drive[j] = s.online[j];
  }

 private:
  JointTargets goal_;
  bool learned_;
};

struct CollisionWorld {
  std::unique_ptr<Robot> robot;
  std::vector<Alert> alerts;
  Subscription sub;
  CollisionWorld() {
    RobotConfig cfg = RobotConfig::load_file(std::string(JOHNNY_TEST_DATA) + "/robot_config.json");
    // the Studio placeholder limits are wide; use +-180 deg everywhere so only collision stops the arm
    robot = std::make_unique<Robot>(cfg, RobotHardware::mock(cfg, false));
    sub = robot->alerts().subscribe_all([this](const Alert& a) { alerts.push_back(a); });
    robot->imu().calibrate(0.05);
    robot->imu().start();
    robot->battery().start();
    sleep_until_ns(now_ns() + 30'000'000);
  }
  ~CollisionWorld() {
    robot->imu().stop();
    robot->battery().stop();
  }
  int count(AlertType t) {
    robot->alerts().dispatch_pending();
    int n = 0;
    for (auto& a : alerts) n += a.type == t;
    return n;
  }
};

JointTargets elbow_into_hip() {
  // standing pose with the right elbow swung into the right hip-pitch bracket (from the golden policy poses:
  // right_eblow_joint_1 | right_hip-pitch-rigid-bracket_1). Search the golden file for the deepest such pose.
  const std::string dir = std::string(JOHNNY_RL_EXPORTS) + "/collision";
  std::ifstream f(dir + "/collision_golden.json");
  nlohmann::json g = nlohmann::json::parse(f);
  JointTargets best{};
  double deepest = 0;
  for (auto& row : g.at("golden"))
    for (auto& h : row.at("hits"))
      if (h[2].get<double>() < deepest && row.at("kind") == "random") {
        deepest = h[2];
        for (int j = 0; j < kNumJoints; ++j) best[j] = row.at("q").at(j);
      }
  return best;
}
}  // namespace

TEST(SelfCollisionStage, BlocksScriptedAlertsOnlyForPolicies) {
  const std::string dir = std::string(JOHNNY_RL_EXPORTS) + "/collision";
  if (!std::filesystem::exists(dir + "/johnny_collision.xml")) GTEST_SKIP() << "no collision export";
  auto checker = std::shared_ptr<SelfCollisionChecker>(SelfCollisionChecker::load(dir + "/johnny_collision.xml"));
  JointTargets goal = elbow_into_hip();
  ASSERT_GT(checker->check(goal), 0);

  for (bool learned : {false, true}) {
    CollisionWorld w;
    SafetyConfig sc;
    sc.fall_detection = false;
    ControlLoop loop(*w.robot, sc);
    loop.setCollisionChecker(checker);
    RtLoopConfig cfg;
    cfg.tree = nlohmann::json::parse(R"({"name":"rt_loop","children":[{"name":"safety","children":[
        {"name":"self_collision","enabled":true,"params":{"mode_policy":"alert","mode_scripted":"block"}}]}]})");
    // wide joint limits so only the collision check can stop the motion
    JointTargets lo, hi;
    lo.fill(-3.2);
    hi.fill(3.2);
    loop.safety().set_limits(lo, hi);
    auto warn = loop.configure(cfg);
    EXPECT_TRUE(warn.empty());
    loop.tick();
    loop.setSource(std::make_unique<GoToSource>(goal, learned));
    for (int i = 0; i < 150; ++i) {  // 3 s at 4 rad/s: enough to reach any goal
      loop.tick();
      sleep_until_ns(now_ns() + 1'000'000);
    }
    const JohnnyState& s = loop.lastState();
    // final commanded targets
    JointTargets tgt{};
    for (int j = 0; j < kNumJoints; ++j) tgt[j] = w.robot->joint(j).target();
    int hits_at_target = checker->check(tgt);
    EXPECT_EQ(w.count(AlertType::SelfCollision), 1) << "learned=" << learned;  // once per source entry
    if (learned) {
      EXPECT_GT(hits_at_target, 0);  // policies are never blocked
      EXPECT_GT(s.self_collision_ticks, 100u);
    } else {
      EXPECT_EQ(hits_at_target, 0);  // held at the last safe target
      EXPECT_TRUE(s.safety_flags & kFlagSelfCollision);
    }
  }
}
