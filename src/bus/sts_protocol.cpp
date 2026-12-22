#include "bus/sts_protocol.h"

#include <iterator>

namespace johnny::sts {
namespace {
constexpr RegInfo kRegs[] = {
    {0, "firmware_major", 1, false, true, -1}, {1, "firmware_minor", 1, false, true, -1},
    {3, "servo_major", 1, false, true, -1}, {4, "servo_minor", 1, false, true, -1},
    {5, "id", 1, true, true, -1}, {6, "baud_rate", 1, true, true, -1},
    {7, "return_delay", 1, true, true, -1}, {8, "response_level", 1, true, true, -1},
    {9, "min_angle_limit", 2, true, true, -1}, {11, "max_angle_limit", 2, true, true, -1},
    {13, "max_temperature", 1, true, true, -1}, {14, "max_input_voltage", 1, true, true, -1},
    {15, "min_input_voltage", 1, true, true, -1}, {16, "max_torque", 2, true, true, -1},
    {18, "phase", 1, true, true, -1}, {19, "unloading_condition", 1, true, true, -1},
    {20, "led_alarm", 1, true, true, -1}, {21, "p_coefficient", 1, true, true, -1},
    {22, "d_coefficient", 1, true, true, -1}, {23, "i_coefficient", 1, true, true, -1},
    {24, "min_startup_force", 2, true, true, -1}, {26, "cw_dead_zone", 1, true, true, -1},
    {27, "ccw_dead_zone", 1, true, true, -1}, {28, "protection_current", 2, true, true, -1},
    {30, "angular_resolution", 1, true, true, -1}, {31, "position_offset", 2, true, true, 11},
    {33, "mode", 1, true, true, -1}, {34, "protective_torque", 1, true, true, -1},
    {35, "protection_time", 1, true, true, -1}, {36, "overload_torque", 1, true, true, -1},
    {37, "speed_p", 1, true, true, -1}, {38, "overcurrent_time", 1, true, true, -1},
    {39, "speed_i", 1, true, true, -1}, {40, "torque_enable", 1, true, false, -1},
    {41, "acceleration", 1, true, false, -1}, {42, "goal_position", 2, true, false, 15},
    {44, "goal_time", 2, true, false, -1}, {46, "goal_speed", 2, true, false, -1},
    {48, "torque_limit", 2, true, false, -1}, {55, "lock", 1, true, false, -1},
    {56, "present_position", 2, false, false, 15}, {58, "present_speed", 2, false, false, 15},
    {60, "present_load", 2, false, false, 10}, {62, "present_voltage", 1, false, false, -1},
    {63, "present_temperature", 1, false, false, -1}, {64, "async_write_flag", 1, false, false, -1},
    {65, "status", 1, false, false, -1}, {66, "moving", 1, false, false, -1},
    {69, "present_current", 2, false, false, 15},
};
constexpr std::size_t kNumRegs = std::size(kRegs);
}  // namespace

const RegInfo* reg_info(std::uint8_t addr) {
  for (std::size_t i = 0; i < kNumRegs; ++i)
    if (kRegs[i].addr == addr) return &kRegs[i];
  return nullptr;
}
std::span<const RegInfo> all_registers() { return {kRegs, kNumRegs}; }

std::uint8_t checksum(std::span<const std::uint8_t> body) {
  unsigned s = 0;
  for (auto b : body) s += b;
  return static_cast<std::uint8_t>(~s & 0xFF);
}

Bytes packet(std::uint8_t id, std::uint8_t instr, std::span<const std::uint8_t> params) {
  Bytes p{0xFF, 0xFF, id, static_cast<std::uint8_t>(params.size() + 2), instr};
  p.insert(p.end(), params.begin(), params.end());
  p.push_back(checksum(std::span(p).subspan(2)));
  return p;
}

int decode(std::uint32_t raw, int sign_bit) {
  if (sign_bit >= 0 && (raw & (1u << sign_bit))) return -static_cast<int>(raw & ~(1u << sign_bit));
  return static_cast<int>(raw);
}

std::uint32_t encode(int value, int sign_bit) {
  if (sign_bit >= 0 && value < 0) return static_cast<std::uint32_t>(-value) | (1u << sign_bit);
  return static_cast<std::uint32_t>(value);
}

void put_u16(Bytes& out, std::uint16_t v) {
  out.push_back(static_cast<std::uint8_t>(v & 0xFF));
  out.push_back(static_cast<std::uint8_t>(v >> 8));
}

void StatusParser::feed(std::span<const std::uint8_t> data) { buf_.insert(buf_.end(), data.begin(), data.end()); }

std::optional<StatusPacket> StatusParser::pop() {
  for (;;) {
    std::size_t i = 0;
    while (i + 1 < buf_.size() && !(buf_[i] == 0xFF && buf_[i + 1] == 0xFF)) ++i;
    if (i > 0) {
      buf_.erase(buf_.begin(), buf_.begin() + static_cast<long>(i));
      ++dropped;
    }
    // a third 0xFF means the first one was noise: the header is the last FF FF before the ID
    while (buf_.size() >= 3 && buf_[2] == 0xFF) buf_.erase(buf_.begin());
    if (buf_.size() < 4) return std::nullopt;
    std::size_t len = buf_[3];
    if (len < 2) {  // impossible length: skip this header
      buf_.erase(buf_.begin(), buf_.begin() + 2);
      ++dropped;
      continue;
    }
    std::size_t total = 4 + len;  // FF FF ID LEN [ERR PARAMS... CHK] (LEN bytes)
    if (buf_.size() < total) return std::nullopt;
    std::span<const std::uint8_t> body(buf_.data() + 2, len + 1);  // ID LEN ERR PARAMS
    if (checksum(body) != buf_[total - 1]) {
      buf_.erase(buf_.begin(), buf_.begin() + 2);
      ++dropped;
      continue;
    }
    StatusPacket pk;
    pk.id = buf_[2];
    pk.error = buf_[4];
    pk.params.assign(buf_.begin() + 5, buf_.begin() + static_cast<long>(total - 1));
    buf_.erase(buf_.begin(), buf_.begin() + static_cast<long>(total));
    return pk;
  }
}

}  // namespace johnny::sts
