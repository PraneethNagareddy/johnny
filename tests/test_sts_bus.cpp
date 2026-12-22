#include <gtest/gtest.h>

#include "bus/mock_sts.h"
#include "bus/sts_bus.h"

using namespace johnny;
using namespace johnny::sts;

namespace {
MockStsPort::Options fast() {
  MockStsPort::Options o;
  o.model_wire_time = false;
  return o;
}
Bytes status_bytes(std::uint8_t id, Bytes params) {
  Bytes body{id, static_cast<std::uint8_t>(params.size() + 2), 0};
  body.insert(body.end(), params.begin(), params.end());
  Bytes p{0xFF, 0xFF};
  p.insert(p.end(), body.begin(), body.end());
  p.push_back(checksum(body));
  return p;
}
}  // namespace

TEST(StsBus, PingReadWrite) {
  MockStsPort port({1, 2, 3}, fast());
  StsBus bus(port);
  EXPECT_TRUE(bus.ping(2));
  EXPECT_FALSE(bus.ping(9));
  bus.write_reg(1, kRegGoalPosition, 3000);
  EXPECT_EQ(bus.read_reg(1, kRegGoalPosition), 3000);
  bus.write_reg(2, kRegPositionOffset, -12);  // EEPROM unlock / re-lock path
  EXPECT_EQ(bus.read_reg(2, kRegPositionOffset), -12);
  EXPECT_EQ(bus.read_reg(2, kRegLock), 1);
}

TEST(StsBus, CalibrationMakesPresent2048) {
  MockStsPort port({3}, fast());
  StsBus bus(port);
  std::uint8_t cal = 128;
  bus.write(3, kRegTorqueEnable, std::span(&cal, 1));
  EXPECT_EQ(bus.read_reg(3, kRegPresentPosition), 2048);
}

TEST(StsBus, StrayLateReplyIsSkipped) {
  MockStsPort port({1, 2}, fast());
  StsBus bus(port);
  bus.write_reg(1, kRegGoalPosition, 1000);
  Bytes stale = status_bytes(2, {0x00, 0x00});
  port.inject_late_bytes(stale);
  EXPECT_EQ(bus.read_reg(1, kRegGoalPosition), 1000);
}

TEST(StsBus, SyncReadWithMissingServoLeavesGap) {
  MockStsPort port({1, 2, 3, 5}, fast());
  StsBus bus(port);
  std::vector<std::uint8_t> ids{1, 2, 3, 4, 5};
  std::vector<std::uint8_t> out(ids.size() * 4);
  bool ok[5];
  int got = bus.sync_read(ids, kRegPresentPosition, 4, out, ok);
  EXPECT_EQ(got, 4);
  EXPECT_TRUE(ok[0] && ok[1] && ok[2] && ok[4]);
  EXPECT_FALSE(ok[3]);
  EXPECT_EQ(bus.stats().missing_replies, 1u);
}

TEST(StsBus, SyncReadChunksAndFallback) {
  std::set<std::uint8_t> all;
  for (int i = 1; i <= 18; ++i) all.insert(static_cast<std::uint8_t>(i));
  MockStsPort port(all, fast());
  std::vector<std::uint8_t> ids(all.begin(), all.end());
  std::vector<std::uint8_t> out(18 * 15);
  bool ok[18];
  for (bool sync : {true, false}) {
    BusOptions o;
    o.use_sync_read = sync;
    o.sync_read_chunk = 7;
    StsBus bus(port, o);
    EXPECT_EQ(bus.sync_read(ids, kRegPresentPosition, 15, out, ok), 18) << "sync=" << sync;
  }
}

TEST(StsBus, SyncWriteThenRead) {
  MockStsPort port({1, 2}, fast());
  StsBus bus(port);
  std::vector<std::uint8_t> ids{1, 2};
  std::vector<std::uint8_t> data{0xE8, 0x03, 0xD0, 0x07};  // 1000, 2000
  bus.sync_write(kRegGoalPosition, 2, ids, data);
  EXPECT_EQ(bus.read_reg(1, kRegGoalPosition), 1000);
  EXPECT_EQ(bus.read_reg(2, kRegGoalPosition), 2000);
}

TEST(StsBus, ServoMovesTowardGoalWithTorque) {
  MockStsPort port({1}, fast());
  StsBus bus(port);
  int start = bus.read_reg(1, kRegPresentPosition);
  bus.write_reg(1, kRegGoalPosition, start + 300);
  bus.write_reg(1, kRegTorqueEnable, 1);
  sleep_until_ns(now_ns() + 300'000'000);
  int now = bus.read_reg(1, kRegPresentPosition);
  EXPECT_GT(now, start + 200);
}

TEST(StsBus, WireTimeModelGivesRealisticCycle) {
  std::set<std::uint8_t> all;
  for (int i = 1; i <= 18; ++i) all.insert(static_cast<std::uint8_t>(i));
  MockStsPort port(all);  // wire-time model on
  StsBus bus(port);
  std::vector<std::uint8_t> ids(all.begin(), all.end());
  std::vector<std::uint8_t> out(18 * 4);
  bool ok[18];
  Nanos t = now_ns();
  EXPECT_EQ(bus.sync_read(ids, kRegPresentPosition, 4, out, ok), 18);
  double ms = ns_to_us(now_ns() - t) / 1e3;
  EXPECT_GT(ms, 1.5);  // 180 reply bytes at 1 Mbaud alone = 1.8 ms
  EXPECT_LT(ms, 15.0);
}
