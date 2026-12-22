// Skill layer: resources, keyframes, SkillManager planning / parallelism / alerts, PolicySkill start blend in the loop.
#include <gtest/gtest.h>

#include <filesystem>
#include <numbers>

#include "control/control_loop.h"
#include "robot/robot.h"
#include "skills/skill_manager.h"

using namespace johnny;

namespace {
RobotConfig studio_cfg() { return RobotConfig::load_file(std::string(JOHNNY_TEST_DATA) + "/robot_config.json"); }
std::string exports() { return JOHNNY_RL_EXPORTS; }
bool have_exports() { return std::filesystem::exists(exports() + "/omni_e1t/policy.json"); }

struct World {
  std::unique_ptr<Robot> robot;
  std::vector<Alert> alerts;
  Subscription sub;
  World() {
    RobotConfig cfg = studio_cfg();
    robot = std::make_unique<Robot>(cfg, RobotHardware::mock(cfg, false));
    sub = robot->alerts().subscribe_all([this](const Alert& a) { alerts.push_back(a); });
    robot->imu().calibrate(0.05);
    robot->imu().start();
    robot->battery().start();
    sleep_until_ns(now_ns() + 30'000'000);
  }
  ~World() {
    robot->imu().stop();
    robot->battery().stop();
  }
  void run(ControlLoop& loop, int ticks) {
    for (int i = 0; i < ticks; ++i) {
      robot->alerts().dispatch_pending();
      loop.tick();
      sleep_until_ns(now_ns() + 1'000'000);
    }
  }
  std::string log_text() {
    robot->alerts().dispatch_pending();
    std::string s;
    for (auto& a : alerts) s += std::string(a.text_sv()) + "\n";
    return s;
  }
};

JohnnyState state(Posture p) {
  JohnnyState s;
  s.posture = p;
  s.imu.ok = true;
  s.imu_fresh = true;
  s.battery.ok = true;
  s.battery.voltage = 11.8;
  s.online.fill(true);
  return s;
}

const char* kWave = R"({"name": "wave", "keyframes": [
  {"t": 0.4, "q": {"right-arm-pitch": -1.0}}, {"t": 0.8, "q": {"right-arm-elbow": 0.8}}]})";
const char* kLean = R"({"name": "lean", "keyframes": [{"t": 0.5, "q": {"left-knee": 0.3, "right-knee": 0.3}}]})";
const char* kStandUp = R"({"name": "stand_up", "postures": ["Sitting"], "result_posture": "Standing",
  "fall_detection": false, "keyframes": [{"t": 1.0, "q": {"left-knee": 0.0, "right-knee": 0.0}}]})";
const char* kGetUp = R"({"name": "getup", "postures": ["LyingFaceUp", "LyingFaceDown", "Fallen"],
  "result_posture": "Sitting", "interruptible": "never", "fall_detection": false,
  "keyframes": [{"t": 2.0, "q": {"left-knee": 1.5, "right-knee": 1.5}}]})";
}  // namespace

TEST(Skills, ResourcesMapToMjcfJoints) {
  JointMask m = joints_of(kRightArm | kLeftLeg);
  for (int j = 0; j < kNumJoints; ++j) EXPECT_EQ(m[j], j < 3 || (j >= 6 && j < 12)) << j;
  EXPECT_EQ(resources_of(joints_of(kLegs)), kLegs);
  EXPECT_EQ(resources_to_string(kArms), "RightArm|LeftArm");
  EXPECT_EQ(parse_resource("Legs"), kLegs);
}

TEST(Skills, KeyframeMinJerkCarriesForwardAndDrivesOnlyListedJoints) {
  auto k = KeyframeSkill::from_json(kWave);
  EXPECT_EQ(k->resources(), kRightArm);
  SkillContext ctx;
  JohnnyState s = state(Posture::Standing);
  s.q[1] = 0.2;  // right-arm-pitch starts at 0.2
  k->enter(ctx, s);
  JointTargets d{};
  JointMask m{};
  for (int i = 0; i < 10; ++i) k->step(s, d, m);  // t = 0.2: half way to frame 0
  EXPECT_NEAR(d[1], 0.2 + (-1.0 - 0.2) * 0.5, 1e-9);
  EXPECT_TRUE(m[1] && m[2]);
  EXPECT_FALSE(m[0] || m[6]);
  for (int i = 0; i < 40; ++i) k->step(s, d, m);  // past the end
  EXPECT_NEAR(d[1], -1.0, 1e-12);                 // carried forward into frame 1
  EXPECT_NEAR(d[2], 0.8, 1e-12);
  EXPECT_FALSE(k->done());  // not a transition skill: holds the last frame
  EXPECT_THROW(KeyframeSkill::from_json(R"({"name":"x","keyframes":[{"t":1,"q":{"nope":1}}]})"), std::exception);
}

TEST(SkillManager, PlansTransitionChainOrRejects) {
  if (!have_exports()) GTEST_SKIP();
  World w;
  SkillManager sm(*w.robot);
  auto warn = sm.load_config(std::string(JOHNNY_TEST_DATA) + "/../../config/skills.json", exports());
  EXPECT_TRUE(warn.empty()) << warn.front();
  for (auto n : {"walk", "run", "squat", "oneleg", "getup", "sit", "safe_sit", "scoot_back", "scoot_fwd", "hold",
                 "relax", "estop"})
    EXPECT_TRUE(sm.find(n)) << n;

  // StandFromSit = getup entered from Sitting (johnny-rl: 10/10 nominal)
  auto r = sm.request("walk", {}, state(Posture::Sitting));
  ASSERT_EQ(r.status, SkillManager::Status::Accepted) << r.str();
  EXPECT_EQ(r.chain, (std::vector<std::string>{"getup", "walk"}));
  // a posture with no way out -> rejected with the reason
  r = sm.request("walk", {}, state(Posture::Falling));
  EXPECT_EQ(r.status, SkillManager::Status::Rejected);
  EXPECT_NE(r.str().find("no transition from falling"), std::string::npos) << r.str();
  // standing -> scoot (needs Sitting): sit first
  r = sm.request("scoot_back", {}, state(Posture::Standing));
  EXPECT_EQ(r.chain, (std::vector<std::string>{"sit", "scoot_back"})) << r.str();
  sm.add(KeyframeSkill::from_json(kStandUp));
  // lying -> getup (getup3_e1, result Standing) -> walk
  r = sm.request("walk", {}, state(Posture::LyingFaceDown));
  EXPECT_EQ(r.chain, (std::vector<std::string>{"getup", "walk"})) << r.str();
  // lying -> squat: getup, then squat
  r = sm.request("squat", {0, 0, 0, 0.5, 0}, state(Posture::LyingSide));
  EXPECT_EQ(r.chain, (std::vector<std::string>{"getup", "squat"})) << r.str();

  // battery critical / leg fault -> rejected with reasons, even through a chain
  JohnnyState s = state(Posture::Standing);
  s.battery.critical = true;
  s.battery.voltage = 10.1;
  s.faulty_joints = 1u << 14;  // right-hip-pitch
  r = sm.request("walk", {}, s);
  EXPECT_EQ(r.status, SkillManager::Status::Rejected);
  EXPECT_NE(r.str().find("battery critical (10.10 V)"), std::string::npos) << r.str();
  EXPECT_NE(r.str().find("right-hip-pitch fault"), std::string::npos) << r.str();
  EXPECT_EQ(sm.request("fly", {}, s).status, SkillManager::Status::Rejected);

  // trained-range clamp reported
  r = sm.request("walk", {0.5, 0, 0}, state(Posture::Standing));
  EXPECT_TRUE(r.clamped);
  EXPECT_NEAR(static_cast<PolicySkill*>(sm.find("walk"))->command()[0], 0.2, 1e-12);
}

TEST(SkillManager, NoChainRejectsUnlessPostureHoldsNow) {
  // real robot 2026-12-22: held by hand with bent knees -> "squatting" -> walk planned safe_sit -> getup -> walk
  if (!have_exports()) GTEST_SKIP();
  World w;
  SkillManager sm(*w.robot);
  sm.load_config(std::string(JOHNNY_TEST_DATA) + "/../../config/skills.json", exports());
  ASSERT_TRUE(sm.allow_chains);
  auto r = sm.request("walk", {}, state(Posture::Squatting));
  ASSERT_EQ(r.status, SkillManager::Status::Accepted) << r.str();
  EXPECT_EQ(r.chain, (std::vector<std::string>{"safe_sit", "getup", "walk"})) << r.str();

  SkillManager sm2(*w.robot);
  sm2.load_config(std::string(JOHNNY_TEST_DATA) + "/../../config/skills.json", exports());
  sm2.allow_chains = false;
  r = sm2.request("walk", {}, state(Posture::Squatting));
  EXPECT_EQ(r.status, SkillManager::Status::Rejected);
  EXPECT_NE(r.str().find("posture squatting: walk can't start; chains off"), std::string::npos) << r.str();
  EXPECT_NE(r.str().find("would run safe_sit -> getup -> walk"), std::string::npos) << r.str();
  r = sm2.request("run", {0.4, 0, 0}, state(Posture::Standing));
  EXPECT_EQ(r.status, SkillManager::Status::Rejected) << r.str();
  // the precondition holds directly: accepted as usual
  r = sm2.request("walk", {}, state(Posture::Standing));
  EXPECT_EQ(r.status, SkillManager::Status::Accepted) << r.str();
  EXPECT_EQ(r.chain, (std::vector<std::string>{"walk"}));
}

TEST(SkillManager, ParallelOnlyWithDisjointResourcesAndQueuesBehindNever) {
  World w;
  SkillManager sm(*w.robot);
  sm.add(KeyframeSkill::from_json(kWave));
  sm.add(KeyframeSkill::from_json(kLean));
  sm.add(KeyframeSkill::from_json(kGetUp));
  ControlLoop loop(*w.robot);
  loop.setSkillSource(&sm);
  loop.post(Command::make_skill("wave"));
  w.run(loop, 2);
  loop.post(Command::make_skill("lean"));
  w.run(loop, 2);
  EXPECT_EQ(sm.active(), "wave+lean");  // arm + legs: disjoint
  // hold claims all limbs: replaces both
  loop.post(Command::make_skill("hold"));
  w.run(loop, 2);
  EXPECT_EQ(sm.active(), "hold");
  // never-interruptible getup (forced lying posture via direct request) -> later requests are queued
  JohnnyState lying = state(Posture::LyingFaceUp);
  ASSERT_EQ(sm.request("getup", {}, lying).status, SkillManager::Status::Accepted) << sm.last_result().str();
  w.run(loop, 2);
  EXPECT_EQ(sm.active(), "getup");
  // the arm is free: a wave runs beside the get-up; the legs are not: lean is queued
  EXPECT_EQ(sm.request("wave", {}, state(Posture::Standing)).status, SkillManager::Status::Accepted);
  EXPECT_EQ(sm.request("lean", {}, state(Posture::Standing)).status, SkillManager::Status::Queued);
  w.run(loop, 2);
  EXPECT_EQ(sm.active(), "getup+wave");
  w.run(loop, 110);  // getup finishes (2 s) -> hold -> the queued lean runs
  EXPECT_NE(sm.active().find("lean"), std::string::npos) << sm.active();
}

TEST(SkillManager, WalkBlendsIntoStartPoseThenRunsPolicyWithCtrlRangeClamp) {
  if (!have_exports()) GTEST_SKIP();
  World w;
  SkillManager sm(*w.robot);
  sm.load_config(std::string(JOHNNY_TEST_DATA) + "/../../config/skills.json", exports());
  SafetyConfig sc;
  ControlLoop loop(*w.robot, sc);
  loop.setSkillSource(&sm);
  // wide config limits so only the policy ctrl range can clamp
  JointTargets lo, hi;
  lo.fill(-3.2);
  hi.fill(3.2);
  loop.safety().set_limits(lo, hi);
  w.run(loop, 15);  // posture classifier: Standing
  ASSERT_EQ(loop.lastState().posture, Posture::Standing) << to_string(loop.lastState().posture);
  loop.post(Command::make_skill("walk"));
  w.run(loop, 3);
  auto* walk = static_cast<PolicySkill*>(sm.find("walk"));
  EXPECT_EQ(sm.active(), "walk") << sm.last_result().str();
  EXPECT_EQ(walk->phase(), PolicySkill::Phase::Blend);
  EXPECT_FALSE(sm.learned());          // the blend is scripted (self-collision may block it)
  w.run(loop, 77);                     // 1.5 s blend + settle
  EXPECT_EQ(walk->phase(), PolicySkill::Phase::Settle);
  for (int j = 0; j < kNumJoints; ++j) EXPECT_NEAR(w.robot->joint(j).target(), walk->start_pose()[j], 2e-3) << j;
  w.run(loop, 15);
  EXPECT_EQ(walk->phase(), PolicySkill::Phase::Run);
  EXPECT_TRUE(sm.learned());
  // safety clamp = the export's ctrl range while the policy runs
  auto ex = policy::PolicyExport::load(exports() + "/omni_e1t");
  for (int j = 0; j < kNumJoints; ++j) {
    EXPECT_DOUBLE_EQ(loop.safety().lo()[j], ex.ctrl_lo[j]);
    EXPECT_DOUBLE_EQ(loop.safety().hi()[j], ex.ctrl_hi[j]);
  }
  // velocity stream: clamped, decays to zero after 0.5 s without refresh
  Command v;
  v.kind = Command::Kind::Velocity;
  v.vx = 0.5;
  loop.post(v);
  w.run(loop, 2);
  EXPECT_NEAR(walk->command()[0], 0.2, 1e-12);
  w.run(loop, 30);
  EXPECT_NEAR(walk->command()[0], 0.0, 1e-12);
  // walk -> squat: walk stops (standing, phase 0, 1 s) before squat takes over and blends
  loop.post(Command::make_skill("squat", 0, 0, 0, 0.5));
  w.run(loop, 2);
  EXPECT_EQ(sm.active(), "walk");
  EXPECT_EQ(walk->phase(), PolicySkill::Phase::Stopping);
  w.run(loop, 40);
  EXPECT_EQ(sm.active(), "walk");  // not yet: 1 s at rest
  w.run(loop, 30);
  EXPECT_EQ(sm.active(), "squat");
  EXPECT_EQ(static_cast<PolicySkill*>(sm.find("squat"))->phase(), PolicySkill::Phase::Blend);
  // limits back to the config while the squat blend runs (nothing learned)
  EXPECT_DOUBLE_EQ(loop.safety().lo()[0], w.robot->config().joints[0].min_rad);
  EXPECT_EQ(loop.lastState().skill(), "squat");
}

TEST(SkillManager, AlertsAbortToRelaxOrSafeSit) {
  if (!have_exports()) GTEST_SKIP();
  World w;
  SkillManager sm(*w.robot);
  sm.load_config(std::string(JOHNNY_TEST_DATA) + "/../../config/skills.json", exports());
  SafetyConfig sc;
  sc.fall_detection = false;
  ControlLoop loop(*w.robot, sc);
  loop.setSkillSource(&sm);
  w.run(loop, 15);
  loop.post(Command::make_skill("walk"));
  w.run(loop, 5);
  ASSERT_EQ(sm.active(), "walk");
  // critical battery while the policy runs: stop first (standing still 1 s), then safe_sit from the target
  w.run(loop, 100);  // walk is running
  ASSERT_TRUE(sm.learned());
  w.robot->alerts().publish(Alert::make(AlertType::CriticalBattery, Severity::Critical, "test"));
  w.run(loop, 2);
  EXPECT_EQ(sm.active(), "walk");
  EXPECT_EQ(static_cast<PolicySkill*>(sm.find("walk"))->phase(), PolicySkill::Phase::Stopping);
  w.run(loop, 60);
  EXPECT_EQ(sm.active(), "safe_sit");
  w.run(loop, 130);  // 2.5 s -> done -> hold
  EXPECT_EQ(sm.active(), "hold");
  // fell -> relax
  w.robot->alerts().publish(Alert::make(AlertType::FellDown, Severity::Critical, "test"));
  w.run(loop, 2);
  EXPECT_EQ(sm.active(), "relax");
  EXPECT_NE(w.log_text().find("fell: relaxed"), std::string::npos);
  // after the crouch (squatting) walking is planned through the graph: sit down, stand up via getup, walk
  loop.post(Command::make_skill("walk"));
  w.run(loop, 2);
  EXPECT_NE(sm.last_result().str().find("[safe_sit -> getup -> walk]"), std::string::npos) << sm.last_result().str();
}

TEST(SkillManager, LegServoFaultStopsWalkingArmFaultDoesNot) {
  if (!have_exports()) GTEST_SKIP();
  World w;
  SkillManager sm(*w.robot);
  sm.load_config(std::string(JOHNNY_TEST_DATA) + "/../../config/skills.json", exports());
  SafetyConfig sc;
  sc.fall_detection = false;
  ControlLoop loop(*w.robot, sc);
  loop.setSkillSource(&sm);
  w.run(loop, 15);
  loop.post(Command::make_skill("walk"));
  w.run(loop, 3);
  ASSERT_EQ(sm.active(), "walk") << sm.last_result().str();
  Alert arm = Alert::make(AlertType::ServoFault, Severity::Warning, "test", "", 0, 1, 2);
  w.robot->alerts().publish(arm);
  w.run(loop, 2);
  EXPECT_EQ(sm.active(), "walk");
  Alert leg = Alert::make(AlertType::ServoFault, Severity::Warning, "test", "", 0, 9, 10);
  w.robot->alerts().publish(leg);
  w.run(loop, 2);
  EXPECT_EQ(sm.active(), "safe_sit");
}

TEST(SkillManager, WalkRunHandOverIsSpeedMatchedWithPhaseCarried) {
  if (!have_exports()) GTEST_SKIP();
  World w;
  SkillManager sm(*w.robot);
  sm.load_config(std::string(JOHNNY_TEST_DATA) + "/../../config/skills.json", exports());
  SafetyConfig sc;
  sc.fall_detection = false;
  ControlLoop loop(*w.robot, sc);
  loop.setSkillSource(&sm);
  w.run(loop, 15);
  // run from standing: walk first (blend + settle), then the hand-over
  loop.post(Command::make_skill("run", 0.3));
  w.run(loop, 2);
  EXPECT_EQ(sm.last_result().chain, (std::vector<std::string>{"walk", "run"})) << sm.last_result().str();
  auto* walk = static_cast<PolicySkill*>(sm.find("walk"));
  auto* run = static_cast<PolicySkill*>(sm.find("run"));
  w.run(loop, 100);  // blend 1.5 s + settle 0.2 s
  ASSERT_EQ(walk->phase(), PolicySkill::Phase::Handover);
  // ramps to 0.2 (0.2 m/s^2: 1 s), holds 1.5 s, then switches
  w.run(loop, 60);
  EXPECT_EQ(sm.active(), "walk");
  EXPECT_NEAR(walk->runtime().trace().obs_raw.empty() ? 0 : walk->command()[0], 0.2, 1e-12);
  double phase_before = 0;
  for (int i = 0; i < 120 && sm.active() == "walk"; ++i) {
    phase_before = walk->gait_phase();
    w.run(loop, 1);
  }
  ASSERT_EQ(sm.active(), "run");
  // the gait phase carried over (one run step later: + dt / 0.6 s)
  EXPECT_NEAR(run->gait_phase(), std::fmod(phase_before + 0.02 / run->runtime().exported().ref.gait_period, 1.0), 0.05);
  EXPECT_TRUE(sm.learned());
  // stop from run: hand over to walk, which then stands
  Command stop;
  stop.kind = Command::Kind::SkillStop;
  loop.post(stop);
  w.run(loop, 2);
  EXPECT_EQ(run->phase(), PolicySkill::Phase::Handover);
  for (int i = 0; i < 200 && sm.active() != "walk"; ++i) w.run(loop, 1);
  EXPECT_EQ(sm.active(), "walk");
  EXPECT_EQ(run->command()[0], 0.2);  // never below 0.2
}

TEST(SkillManager, GetUpFromFaceDownRunsResidualPolicyWithItsRateLimitAndRetries) {
  if (!std::filesystem::exists(exports() + "/getup3_e1/policy.json")) GTEST_SKIP();
  World w;
  SkillManager sm(*w.robot);
  sm.load_config(std::string(JOHNNY_TEST_DATA) + "/../../config/skills.json", exports());
  SafetyConfig sc;
  sc.fall_detection = false;  // the mock IMU is put face down directly
  ControlLoop loop(*w.robot, sc);
  loop.setSkillSource(&sm);
  w.robot->hardware().mock_imu->set_rpy(std::numbers::pi / 2, 0, 0);
  sleep_until_ns(now_ns() + 1'500'000'000);  // Mahony converges on the new attitude
  w.run(loop, 20);
  ASSERT_EQ(loop.lastState().posture, Posture::LyingFaceDown) << to_string(loop.lastState().posture);
  loop.post(Command::make_skill("getup"));
  w.run(loop, 3);
  ASSERT_EQ(sm.active(), "getup") << sm.last_result().str();
  auto* g = static_cast<GetUpSkill*>(sm.find("getup"));
  EXPECT_FALSE(g->runtime().getup_state().face_up);
  EXPECT_TRUE(sm.learned());
  EXPECT_DOUBLE_EQ(loop.safety().config().rate_limit_rad_s, 40.0);  // the export's max_ctrl_speed, not 4
  EXPECT_FALSE(loop.safety().config().fall_detection);
  // never interruptible: walk is queued
  EXPECT_EQ(sm.request("walk").status, SkillManager::Status::Queued);
  // the mock never stands up: after T_script + retry_after_s the attempt restarts from the current pose
  const double T = g->runtime().getup_state().T_script;
  w.run(loop, static_cast<int>((T + 1.0) / 0.02) + 5);
  EXPECT_EQ(g->tries(), 1);
  EXPECT_EQ(sm.active(), "getup");
}

TEST(SkillManager, GuardProfilesFromConfig) {
  if (!have_exports()) GTEST_SKIP();
  RobotConfig cfg = RobotConfig::load_file(std::string(JOHNNY_TEST_DATA) + "/robot_config.json");
  Robot robot(cfg, RobotHardware::mock(cfg, false));
  SkillManager sm(robot);
  auto warn = sm.load_config(std::string(JOHNNY_TEST_DATA) + "/../../config/skills.json", JOHNNY_RL_EXPORTS);
  EXPECT_TRUE(warn.empty()) << warn.front();
  auto sit = sm.find("sit")->guard_profile();
  EXPECT_EQ(sit.overload, OverloadMode::Alert);
  EXPECT_EQ(sit.overload_s, 5);
  EXPECT_FALSE(sit.arm_contact);
  auto walk = sm.find("walk")->guard_profile();  // policy default
  EXPECT_EQ(walk.overload, OverloadMode::Alert);
  EXPECT_FALSE(walk.arm_contact);
  auto hold = sm.find("hold")->guard_profile();  // scripted default
  EXPECT_EQ(hold.overload, OverloadMode::Ease);
  EXPECT_TRUE(hold.arm_contact);
  EXPECT_EQ(sm.find("relax")->guard_profile().overload, OverloadMode::Off);
}
