#include <gtest/gtest.h>

#include "bus/sts_protocol.h"

using namespace johnny::sts;

static Bytes hex(const char* s) {
  Bytes b;
  for (; s[0] && s[1]; s += 2) b.push_back(static_cast<std::uint8_t>(std::stoi(std::string(s, 2), nullptr, 16)));
  return b;
}

// Same vectors as johnny-studio/tests/test_agent.py (checked against the Feetech manual).
TEST(StsProtocol, PacketBytes) {
  EXPECT_EQ(packet(1, kPing), hex("ffff010201fb"));
  std::uint8_t p[2]{56, 2};
  EXPECT_EQ(packet(1, kRead, p), hex("ffff0104023802be"));
}

TEST(StsProtocol, SignMagnitude) {
  EXPECT_EQ(decode(0x8005, 15), -5);
  EXPECT_EQ(encode(-5, 15), 0x8005u);
  EXPECT_EQ(decode(0x0805, 11), -5);
  EXPECT_EQ(encode(-5, 11), 0x0805u);
  EXPECT_EQ(decode(0x8005, -1), 0x8005);
  EXPECT_EQ(decode(encode(1234, 15), 15), 1234);
}

TEST(StsProtocol, RegisterTable) {
  ASSERT_NE(reg_info(42), nullptr);
  EXPECT_EQ(reg_info(42)->size, 2);
  EXPECT_EQ(reg_info(42)->sign_bit, 15);
  EXPECT_EQ(reg_info(31)->sign_bit, 11);
  EXPECT_TRUE(reg_info(31)->eeprom);
  EXPECT_FALSE(reg_info(56)->writable);
  EXPECT_EQ(reg_info(2), nullptr);
  EXPECT_EQ(all_registers().size(), 49u);
}

TEST(StsProtocol, ParserHandlesNoiseSplitsAndBadChecksums) {
  StatusParser ps;
  Bytes good{0xFF, 0xFF, 0x03, 0x04, 0x00, 0x00, 0x08};  // id 3, err 0, params 00 08
  good.push_back(checksum(std::span(good).subspan(2)));
  Bytes bad = good;
  bad.back() ^= 0x55;
  Bytes stream{0x12, 0xFF};  // noise, a lone FF
  stream.insert(stream.end(), bad.begin(), bad.end());
  stream.insert(stream.end(), good.begin(), good.end());
  // feed in two arbitrary pieces
  ps.feed(std::span(stream).subspan(0, 7));
  EXPECT_FALSE(ps.pop().has_value());
  ps.feed(std::span(stream).subspan(7));
  auto pk = ps.pop();
  ASSERT_TRUE(pk.has_value());
  EXPECT_EQ(pk->id, 3);
  EXPECT_EQ(pk->params, (Bytes{0x00, 0x08}));
  EXPECT_FALSE(ps.pop().has_value());
  EXPECT_GE(ps.dropped, 1u);
}
