#include <gtest/gtest.h>

#include <atomic>
#include <thread>
#include <vector>

#include "alerts/alert_bus.h"
#include "core/mpsc_queue.h"
#include "core/seqlock.h"
#include "robot/battery_manager.h"
#include "sensors/mock_sensors.h"

using namespace johnny;

TEST(MpscQueue, FifoAndFull) {
  MpscQueue<int> q(4);
  for (int i = 0; i < 4; ++i) EXPECT_TRUE(q.push(i));
  EXPECT_FALSE(q.push(99));
  EXPECT_EQ(q.dropped(), 1u);
  for (int i = 0; i < 4; ++i) EXPECT_EQ(*q.pop(), i);
  EXPECT_FALSE(q.pop().has_value());
}

TEST(MpscQueue, ManyProducers) {
  MpscQueue<int> q(1 << 14);
  std::vector<std::thread> th;
  for (int p = 0; p < 4; ++p)
    th.emplace_back([&q, p] {
      for (int i = 0; i < 2000; ++i) q.push(p * 100000 + i);
    });
  for (auto& t : th) t.join();
  std::array<int, 4> last{-1, -1, -1, -1};
  int n = 0;
  while (auto v = q.pop()) {
    int p = *v / 100000, i = *v % 100000;
    EXPECT_GT(i, last[p]);  // per-producer order kept
    last[p] = i;
    ++n;
  }
  EXPECT_EQ(n, 8000);
}

TEST(Seqlock, ReadersNeverSeeTornValues) {
  struct Pair {
    std::uint64_t a, b;
  };
  Seqlock<Pair> s;
  s.store({0, ~0ull});
  std::atomic<bool> stop{false};
  std::thread w([&] {
    for (std::uint64_t i = 0; !stop; ++i) s.store({i, ~i});
  });
  for (int k = 0; k < 200000; ++k) {
    Pair p = s.load();
    if (p.b != ~p.a) {
      stop = true;
      w.join();
      FAIL() << "torn read " << p.a << " " << p.b;
    }
  }
  stop = true;
  w.join();
}

TEST(AlertBus, FilteredDeliveryAndRaiiUnsubscribe) {
  AlertBus bus;
  int battery = 0, all = 0, crit = 0;
  auto s1 = bus.subscribe(AlertType::LowBattery, [&](const Alert&) { ++battery; });
  auto s2 = bus.subscribe_all([&](const Alert&) { ++all; });
  {
    auto s3 = bus.subscribe_severity(Severity::Critical, [&](const Alert&) { ++crit; });
    bus.publish(Alert::make(AlertType::LowBattery, Severity::Warning, "battery", "low"));
    bus.publish(Alert::make(AlertType::FellDown, Severity::Critical, "state", "fell"));
    EXPECT_EQ(bus.dispatch_pending(), 2u);
  }  // s3 gone
  bus.publish(Alert::make(AlertType::FellDown, Severity::Critical, "state", "fell again"));
  bus.dispatch_pending();
  EXPECT_EQ(battery, 1);
  EXPECT_EQ(all, 3);
  EXPECT_EQ(crit, 1);
}

TEST(AlertBus, AlertFieldsAndTruncation) {
  Alert a = Alert::make(AlertType::ServoOverheat, Severity::Warning, "a-very-long-source-name-indeed",
                        std::string(200, 'x'), 61.0, 9, 4);
  EXPECT_EQ(a.source_sv().size(), 23u);
  EXPECT_EQ(a.text_sv().size(), 63u);
  EXPECT_EQ(a.joint, 9);
  EXPECT_EQ(a.servo_id, 4);
  EXPECT_EQ(to_string(a.type), "servo_overheat");
}

TEST(AlertBus, DispatcherThreadAndSlowSubscriberDoesNotBlockPublish) {
  AlertBus bus(1024);
  std::atomic<int> got{0};
  auto s = bus.subscribe_all([&](const Alert&) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    ++got;
  });
  bus.start();
  Nanos t = now_ns();
  for (int i = 0; i < 10; ++i) bus.publish(Alert::make(AlertType::Log, Severity::Info, "t"));
  EXPECT_LT(ns_to_us(now_ns() - t), 5000.0);  // publishing never waits for the 20 ms subscriber
  bus.stop();  // drains
  EXPECT_EQ(got.load(), 10);
}

TEST(AlertBus, UnsubscribeFromInsideCallback) {
  AlertBus bus;
  int n = 0;
  Subscription s;
  s = bus.subscribe_all([&](const Alert&) {
    ++n;
    s.reset();
  });
  bus.publish(Alert::make(AlertType::Log, Severity::Info, "t"));
  bus.publish(Alert::make(AlertType::Log, Severity::Info, "t"));
  bus.dispatch_pending();
  EXPECT_EQ(n, 1);
}

TEST(EdgeTrigger, FiresOncePerTransition) {
  EdgeTrigger e;
  EXPECT_EQ(e.update(false), EdgeTrigger::Edge::None);
  EXPECT_EQ(e.update(true), EdgeTrigger::Edge::Rising);
  EXPECT_EQ(e.update(true), EdgeTrigger::Edge::None);
  EXPECT_EQ(e.update(false), EdgeTrigger::Edge::Falling);
}

namespace {
PowerReading reading(double v, double a) {
  PowerReading r;
  r.ok = true;
  r.t = now_ns();
  r.bus_v = v;
  r.current_a = a;
  r.power_w = v * a;
  return r;
}
}  // namespace

TEST(BatteryManager, LevelCurveAndIrCompensation) {
  EXPECT_DOUBLE_EQ(BatteryManager::cell_ocv_to_level(4.2), 100);
  EXPECT_DOUBLE_EQ(BatteryManager::cell_ocv_to_level(2.9), 0);
  EXPECT_NEAR(BatteryManager::cell_ocv_to_level(3.75), 45, 1e-9);
  VoltageSensor vs(nullptr);
  BatteryManager bm(vs, nullptr);
  bm.update(reading(11.25, 0.0), 0.1);  // 3.75 V/cell at rest
  EXPECT_NEAR(bm.batteryLevelEstimate(), 45, 1e-6);
  BatteryManager bm2(vs, nullptr);
  bm2.update(reading(11.25 - 2.0 * 0.12, 2.0), 0.1);  // same pack, 2 A load: IR drop compensated
  EXPECT_NEAR(bm2.batteryLevelEstimate(), 45, 1e-6);
  EXPECT_TRUE(bm2.isDischarging());
  EXPECT_FALSE(bm2.isCharging());
}

TEST(BatteryManager, LowCriticalHysteresisAndAlerts) {
  AlertBus bus;
  std::vector<AlertType> seen;
  auto sub = bus.subscribe_all([&](const Alert& a) { seen.push_back(a.type); });
  VoltageSensor vs(nullptr);
  BatteryManager bm(vs, &bus);
  for (int i = 0; i < 5; ++i) bm.update(reading(10.0, 1.0), 0.1);  // 0.5 s sag: ignored
  EXPECT_FALSE(bm.isLowBattery());
  for (int i = 0; i < 15; ++i) bm.update(reading(10.0, 1.0), 0.1);
  EXPECT_TRUE(bm.isLowBattery());
  EXPECT_TRUE(bm.isCriticallyLowBattery());
  for (int i = 0; i < 15; ++i) bm.update(reading(10.4, 1.0), 0.1);  // above critical, below clear: stays
  EXPECT_TRUE(bm.isCriticallyLowBattery());
  for (int i = 0; i < 15; ++i) bm.update(reading(11.2, 1.0), 0.1);
  EXPECT_FALSE(bm.isCriticallyLowBattery());
  EXPECT_FALSE(bm.isLowBattery());
  for (int i = 0; i < 3; ++i) bm.update(reading(12.4, -0.8), 0.1);  // charger plugged
  EXPECT_TRUE(bm.isCharging());
  bm.update(reading(11.9, 0.5), 0.1);
  bus.dispatch_pending();
  std::vector<AlertType> want{AlertType::LowBattery, AlertType::CriticalBattery, AlertType::BatteryOk,
                              AlertType::Charging, AlertType::ChargingStopped};
  EXPECT_EQ(seen, want);
}

TEST(BatteryManager, PollThreadWithMockSensor) {
  auto mp = std::make_unique<MockPower>();
  mp->volts = 11.7;
  VoltageSensor vs(std::move(mp));
  BatteryManager::Options o;
  o.poll_hz = 100;
  BatteryManager bm(vs, nullptr, o);
  bm.start();
  sleep_until_ns(now_ns() + 50'000'000);
  bm.stop();
  BatteryStatus s = bm.status();
  EXPECT_TRUE(s.ok);
  EXPECT_NEAR(s.voltage, 11.7, 1e-9);
  EXPECT_GT(s.level, 40);
}
