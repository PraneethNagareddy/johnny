// GoalManager in the loop with the real skill layer (mock robot): lifecycle events, clamps, authority, heartbeat.
#include <gtest/gtest.h>

#include <filesystem>
#include <optional>

#include "control/control_loop.h"
#include "goals/goal_manager.h"
#include "robot/robot.h"

using namespace johnny;
using nlohmann::json;

namespace {
struct GWorld {
  std::unique_ptr<Robot> robot;
  std::unique_ptr<SkillManager> sm;
  std::unique_ptr<ControlLoop> loop;
  std::unique_ptr<GoalManager> gm;
  std::vector<GoalEvent> events;
  double t = 0;  // goal-manager clock (s), one tick = 0.02
  std::optional<double> yaw_override;  // the mock IMU can't observe yaw changes; tests inject it
  GWorld() {
    RobotConfig cfg = RobotConfig::load_file(std::string(JOHNNY_TEST_DATA) + "/robot_config.json");
    robot = std::make_unique<Robot>(cfg, RobotHardware::mock(cfg, false));
    robot->imu().calibrate(0.05);
    robot->imu().start();
    robot->battery().start();
    sleep_until_ns(now_ns() + 30'000'000);
    sm = std::make_unique<SkillManager>(*robot);
    sm->load_config(std::string(JOHNNY_TEST_DATA) + "/../../config/skills.json", JOHNNY_RL_EXPORTS);
    SafetyConfig sc;
    sc.fall_detection = false;
    loop = std::make_unique<ControlLoop>(*robot, sc);
    loop->setSkillSource(sm.get());
    GoalConfig gc;
    gm = std::make_unique<GoalManager>(
        gc, GoalManager::skills_of(*sm), [this](const Command& c) { loop->post(c); },
        [this] { return sm->status(); },
        [this] {
          JohnnyState s = robot->state().latest();
          if (yaw_override) s.imu.yaw = *yaw_override;
          return s;
        });
    gm->add_sink([this](const GoalEvent& e) { events.push_back(e); });
  }
  ~GWorld() {
    robot->imu().stop();
    robot->battery().stop();
  }
  void run(int ticks, bool heartbeat = true) {
    for (int i = 0; i < ticks; ++i) {
      robot->alerts().dispatch_pending();
      loop->tick();
      t += 0.02;
      if (heartbeat) gm->heartbeat(GoalSource::Planner, t);
      gm->update(t);
      sleep_until_ns(now_ns() + 1'000'000);
    }
  }
  std::vector<std::string> statuses(const std::string& id) {
    std::vector<std::string> v;
    for (auto& e : events)
      if (e.id == id && (v.empty() || v.back() != to_string(e.status))) v.emplace_back(to_string(e.status));
    return v;
  }
  const GoalEvent* last(const std::string& id) {
    for (auto it = events.rbegin(); it != events.rend(); ++it)
      if (it->id == id) return &*it;
    return nullptr;
  }
  bool run_until_final(const std::string& id, int max_ticks) {
    for (int i = 0; i < max_ticks; ++i) {
      run(1);
      std::string s = gm->status(id).value("status", "");
      if (s != "queued" && s != "active") return true;
    }
    return false;
  }
};
bool have() { return std::filesystem::exists(std::string(JOHNNY_RL_EXPORTS) + "/omni_e1t/policy.json"); }
}  // namespace

TEST(Goals, SkillVelocityAndSitLifecycleWithClamps) {
  if (!have()) GTEST_SKIP();
  GWorld w;
  w.run(15);
  // stand: walk policy running = succeeded
  auto e = w.gm->submit(json{{"id", "g1"}, {"type", "skill"}, {"params", {{"skill", "stand"}}}}, GoalSource::Planner, w.t);
  EXPECT_EQ(e.status, GoalStatus::Queued);
  bool fin = w.run_until_final("planner:g1", 200);
  ASSERT_TRUE(fin);
  EXPECT_EQ(w.statuses("planner:g1"), (std::vector<std::string>{"queued", "accepted", "active", "succeeded"}));
  // velocity: clamped and reported, runs for duration_s, then stops
  e = w.gm->submit(json{{"id", "g2"}, {"type", "velocity"}, {"timeout_s", 10},
                        {"params", {{"vx", 0.5}, {"vy", 0.0}, {"yaw", 0.0}, {"duration_s", 1.0}}}},
                   GoalSource::Planner, w.t);
  EXPECT_EQ(e.clamped["vx"], json::array({0.5, 0.2}));
  for (int i = 0; i < 30; ++i) w.run(1);
  auto* walk = static_cast<PolicySkill*>(w.sm->find("walk"));
  EXPECT_NEAR(walk->command()[0], 0.2, 1e-12);  // the goal's (clamped) velocity reached the policy
  ASSERT_TRUE(w.run_until_final("planner:g2", 100));
  EXPECT_EQ(w.statuses("planner:g2").back(), "succeeded");
  // sit (transition skill): walk stops first, sit plays 5.3 s, succeeded when it finishes
  w.gm->submit(json{{"id", "g3"}, {"type", "skill"}, {"params", {{"skill", "sit"}}}}, GoalSource::Planner, w.t);
  fin = w.run_until_final("planner:g3", 600);
  ASSERT_TRUE(fin);
  EXPECT_EQ(w.statuses("planner:g3").back(), "succeeded") << (w.last("planner:g3")->reasons.empty() ? "" : w.last("planner:g3")->reasons[0]);
  // the planner's reasoning loop gets the skill layer's reasons (battery critical refuses locomotion)
  w.robot->hardware().mock_power->volts = 10.0;
  for (int i = 0; i < 300 && !w.robot->battery().status().critical; ++i) w.run(5);  // wall-clock 1 s hold
  ASSERT_TRUE(w.robot->battery().status().critical);
  w.gm->submit(json{{"id", "g4"}, {"type", "skill"}, {"params", {{"skill", "stand"}}}}, GoalSource::Planner, w.t);
  ASSERT_TRUE(w.run_until_final("planner:g4", 100));
  ASSERT_EQ(w.statuses("planner:g4").back(), "rejected");
  EXPECT_NE(w.last("planner:g4")->reasons.at(0).find("battery critical"), std::string::npos)
      << w.last("planner:g4")->reasons.at(0);
}

TEST(Goals, GuardsAuthorityHeartbeatAndDependencies) {
  if (!have()) GTEST_SKIP();
  GWorld w;
  w.run(15);
  auto rej = [&](json g, const char* why) {
    auto e = w.gm->submit(g, GoalSource::Planner, w.t);
    ASSERT_EQ(e.status, GoalStatus::Rejected) << g.dump();
    EXPECT_NE(e.reasons.at(0).find(why), std::string::npos) << e.reasons.at(0);
  };
  rej(json{{"id", "a"}, {"type", "fly"}}, "unknown goal type");
  rej(json{{"id", "b"}, {"type", "skill"}, {"params", {{"skill", "moonwalk"}}}}, "unknown skill");
  rej(json{{"id", "c"}, {"type", "velocity"}, {"params", {{"vx", 0.1}, {"duration_s", 1}}}}, "need timeout_s");
  rej(json{{"id", "d"}, {"type", "skill"}, {"params", {{"skill", "estop"}}}}, "only from the operator");
  w.run(60);  // past the 1 s rate-limit window
  // dependency: g2 waits for g1; g1 fails -> g2 cancelled
  w.gm->submit(json{{"id", "w1"}, {"type", "wait"}, {"params", {{"duration_s", 0.2}}}}, GoalSource::Planner, w.t);
  w.gm->submit(json{{"id", "w2"}, {"type", "wait"}, {"after", "w1"}, {"params", {{"duration_s", 0.2}}}},
               GoalSource::Planner, w.t);
  ASSERT_TRUE(w.run_until_final("planner:w2", 50));
  EXPECT_EQ(w.statuses("planner:w2").back(), "succeeded");
  // operator preempts the planner
  w.gm->submit(json{{"id", "p1"}, {"type", "wait"}, {"params", {{"duration_s", 5}}}}, GoalSource::Planner, w.t);
  w.run(3);
  w.gm->submit(json{{"id", "o1"}, {"type", "wait"}, {"params", {{"duration_s", 0.1}}}}, GoalSource::Operator, w.t);
  EXPECT_EQ(w.statuses("planner:p1").back(), "preempted");
  EXPECT_EQ(w.last("planner:p1")->by, "operator:o1");
  ASSERT_TRUE(w.run_until_final("operator:o1", 20));
  // heartbeat lost while a planner goal is active -> cancelled
  w.gm->submit(json{{"id", "h1"}, {"type", "wait"}, {"params", {{"duration_s", 10}}}}, GoalSource::Planner, w.t);
  w.run(5);
  w.run(120, /*heartbeat=*/false);  // 2.4 s > heartbeat_s 2
  ASSERT_EQ(w.statuses("planner:h1").back(), "cancelled");
  EXPECT_EQ(w.last("planner:h1")->reasons.at(0), "planner heartbeat lost");
  // rate limit (5 / s)
  w.run(60);
  int rejected = 0;
  for (int i = 0; i < 8; ++i) {
    auto e = w.gm->submit(json{{"id", "r" + std::to_string(i)}, {"type", "wait"}, {"params", {{"duration_s", 0.1}}}},
                          GoalSource::Planner, w.t);
    rejected += e.status == GoalStatus::Rejected;
  }
  EXPECT_EQ(rejected, 3);
  // list + json form of an event
  json l = w.gm->list();
  EXPECT_EQ(l["type"], "goal_list");
  json ev = w.last("planner:h1")->to_json();
  EXPECT_EQ(ev["type"], "goal_status");
  EXPECT_EQ(ev["status"], "cancelled");
}

TEST(Goals, MoveRelativeTurnsClosedLoopOnYaw) {
  if (!have()) GTEST_SKIP();
  GWorld w;
  w.run(15);
  // the mock IMU yaw does not follow the walk; turn it by hand when the yaw command is on
  w.gm->submit(json{{"id", "m1"}, {"type", "move_relative"}, {"timeout_s", 30}, {"params", {{"dx", 0.15}, {"dyaw", 0.5}}}},
               GoalSource::Planner, w.t);
  double yaw = 0.3;  // arbitrary start heading
  w.yaw_override = yaw;
  bool turned = false;
  for (int i = 0; i < 800; ++i) {
    w.run(1);
    auto* walk = static_cast<PolicySkill*>(w.sm->find("walk"));
    if (walk->command()[2] != 0) {
      yaw += walk->command()[2] * 0.02;  // the robot turns at the commanded rate
      w.yaw_override = yaw;
      turned = true;
    }
    std::string s = w.gm->status("planner:m1").value("status", "");
    if (s != "queued" && s != "active") break;
  }
  EXPECT_TRUE(turned);
  EXPECT_EQ(w.statuses("planner:m1").back(), "succeeded");
  EXPECT_NEAR(yaw, 0.3 + 0.5, 0.06);  // closed loop on yaw to within turn_tol
}
