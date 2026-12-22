// Studio protocol (M4): wire format, operator motion through safety, the bus service window and authority.
// The full protocol run against johnny-core --mock --studio is tools/studio_protocol_test.py.
#include <gtest/gtest.h>

#include <atomic>
#include <thread>

#include "control/control_loop.h"
#include "net/studio_server.h"
#include "robot/robot.h"

using namespace johnny;
using nlohmann::json;

namespace {
RobotConfig test_cfg() { return RobotConfig::load_file(std::string(JOHNNY_TEST_DATA) + "/robot_config.json"); }

/// A source that must not be interrupted (stands in for a walking skill).
class BusySource final : public TargetSource {
 public:
  std::string_view name() const override { return "walk"; }
  void enter(Robot&, const JohnnyState&) override {}
  void step(const JohnnyState& s, const Command&, JointTargets& d, JointMask& m) override {
    d = s.q;
    m.fill(false);
  }
  bool learned() const override { return true; }
  bool operator_may_take_over() const override { return false; }
};

struct World {
  RobotConfig cfg = test_cfg();
  Robot robot{cfg, RobotHardware::mock(cfg, false)};
  ControlLoop loop{robot};
  std::atomic<bool> stop{false};
  std::thread th;
  World() {
    robot.imu().calibrate(0.05);
    robot.imu().start();
    robot.battery().start();
  }
  void run() {
    th = std::thread([this] {
      while (!stop) {
        loop.tick();
        robot.alerts().dispatch_pending();
        sleep_until_ns(now_ns() + 5'000'000);
      }
    });
  }
  void ticks(int n) {
    for (int i = 0; i < n; ++i) {
      loop.tick();
      robot.alerts().dispatch_pending();
    }
  }
  ~World() {
    stop = true;
    if (th.joinable()) th.join();
    robot.imu().stop();
    robot.battery().stop();
  }
};
}  // namespace

TEST(Studio, EncodePutsTypeFirstLikePython) {
  EXPECT_EQ(StudioServer::encode({{"type", "telemetry"}, {"a", 1}}), "{\"type\": \"telemetry\", \"a\":1}");
  EXPECT_EQ(StudioServer::encode({{"type", "hello"}}), "{\"type\": \"hello\"}");
  const std::string r = StudioServer::encode({{"type", "reply"}, {"rid", 7}, {"ok", true}, {"result", {{"n", 2}}}});
  EXPECT_EQ(r.rfind("{\"type\": \"reply\", ", 0), 0u) << r;
  EXPECT_EQ(json::parse(r)["result"]["n"], 2);
}

TEST(Studio, OperatorMotionGoesThroughTheRateLimit) {
  World w;
  w.ticks(5);
  const int j = mjcf_index("left-knee");
  const double q0 = w.loop.lastState().q[j];
  Command c{Command::Kind::OperatorJoints};
  c.mask = 1u << j;
  c.q[j] = q0 + 1.0;
  c.torque_on = true;
  w.loop.post(c);
  w.ticks(1);
  EXPECT_EQ(w.loop.sourceName(), "operator");
  EXPECT_TRUE(w.robot.joint(j).servo().torqueEnabled());
  // one 20 ms tick at 4 rad/s: at most 0.08 rad from where it was
  EXPECT_LE(std::abs(w.robot.joint(j).target() - q0), 0.08 + 1e-9);
  EXPECT_GT(std::abs(w.robot.joint(j).target() - q0), 0.01);
  w.ticks(30);
  EXPECT_NEAR(w.robot.joint(j).target(), w.robot.joint(j).config().clamp(q0 + 1.0), 1e-6);
  // a joint that was never named is not driven, and torque-off releases a joint
  Command off{Command::Kind::OperatorTorque};
  off.mask = 1u << j;
  off.torque_on = false;
  w.loop.post(off);
  w.ticks(2);
  EXPECT_FALSE(w.robot.joint(j).servo().torqueEnabled());
}

TEST(Studio, BusLeasePausesTheLoopAndIsRefusedWhileASkillRuns) {
  World w;
  std::string why;
  EXPECT_FALSE(w.loop.acquire_bus(50, &why));  // nobody ticks
  EXPECT_NE(why.find("not answering"), std::string::npos) << why;
  w.run();
  ASSERT_TRUE(w.loop.acquire_bus(500, &why)) << why;
  const auto t0 = w.loop.lastState().tick;
  const auto p0 = w.loop.paused_ticks();
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_EQ(w.loop.lastState().tick, t0);  // paused: nothing published
  EXPECT_GT(w.loop.paused_ticks(), p0);
  EXPECT_EQ(w.robot.bus().read_reg(static_cast<std::uint8_t>(w.robot.joint(0).servo().id()), sts::kRegId),
            w.robot.joint(0).servo().id());
  w.loop.release_bus();
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_GT(w.loop.lastState().tick, t0);
  // a skill that can't be taken over: lease refused, operator motion ignored
  w.stop = true;
  w.th.join();
  w.loop.setSource(std::make_unique<BusySource>());
  w.ticks(2);
  w.stop = false;
  w.run();
  EXPECT_FALSE(w.loop.acquire_bus(500, &why));
  EXPECT_NE(why.find("walk is active"), std::string::npos) << why;
  Command c{Command::Kind::OperatorJoints};
  c.mask = 1u;
  w.loop.post(c);
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  EXPECT_EQ(w.loop.sourceName(), "walk");
  // torque off always wins: everything off, back to monitor
  Command off{Command::Kind::OperatorTorque};
  off.mask = 1u;
  off.torque_on = false;
  w.loop.post(off);
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  EXPECT_EQ(w.loop.sourceName(), "monitor");
}

TEST(Studio, ServerCommandsInProcess) {
  World w;
  w.run();
  StudioOptions so;
  so.config_path = std::string(JOHNNY_TEST_DATA) + "/robot_config.json";
  so.save_config = false;  // never touch the fixture
  so.mock = true;
  StudioServer srv(w.robot, w.loop, nullptr, so);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  json h = srv.hello();
  EXPECT_EQ(h["agent"], "johnny-agent");
  EXPECT_EQ(h["config"]["joints"].size(), 18u);
  json t = srv.telemetry();
  EXPECT_EQ(t["servos"].size(), 18u);
  int ok = 0;
  for (auto& s : t["servos"]) ok += s["ok"].get<bool>();
  EXPECT_EQ(ok, 18);
  EXPECT_TRUE(t["imu"]["ok"].get<bool>());
  const int id = h["config"]["joints"][0]["id"];
  EXPECT_EQ(srv.handle({{"cmd", "read_reg"}, {"id", id}, {"addr", 5}})["value"], id);
  json regs = srv.handle({{"cmd", "read_all_regs"}, {"id", id}});
  EXPECT_GT(regs.size(), 40u);
  srv.handle({{"cmd", "set_joints"}, {"q", {{"left-knee", 0.3}}}});
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  EXPECT_NEAR(w.robot.state().latest().target[mjcf_index("left-knee")], 0.3, 1e-6);
  EXPECT_THROW(srv.handle({{"cmd", "fly"}}), std::invalid_argument);
  // estop: motion refused until clear_faults
  srv.handle({{"cmd", "estop"}});
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_NE(srv.motion_block_reason().find("latched"), std::string::npos);
  EXPECT_THROW(srv.handle({{"cmd", "set_joints"}, {"q", {{"left-knee", 0.1}}}}), std::runtime_error);
  srv.handle({{"cmd", "clear_faults"}});
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_EQ(srv.motion_block_reason(), "");
}
