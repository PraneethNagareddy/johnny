#pragma once
// Feetech STS (STS3215) serial protocol, ported from johnny-studio/agent/sts.py.
//   host->servo : FF FF ID LEN INSTR PARAM... CHK     LEN = nparams + 2
//   servo->host : FF FF ID LEN ERROR PARAM... CHK     CHK = ~(ID+LEN+INSTR/ERR+sum(params)) & 0xFF
// Multi-byte registers are little-endian; some use sign-magnitude (sign bit 15 / 11 / 10).
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace johnny::sts {

using Bytes = std::vector<std::uint8_t>;

enum Instr : std::uint8_t {
  kPing = 0x01, kRead = 0x02, kWrite = 0x03, kRegWrite = 0x04, kAction = 0x05, kReset = 0x06,
  kSyncRead = 0x82, kSyncWrite = 0x83,
};
constexpr std::uint8_t kBroadcast = 0xFE;
constexpr int kTicksPerRev = 4096;

// Register addresses (STS3215 memory table)
enum Reg : std::uint8_t {
  kRegId = 5, kRegBaud = 6, kRegReturnDelay = 7, kRegResponseLevel = 8,
  kRegMinAngle = 9, kRegMaxAngle = 11, kRegMaxTemp = 13,
  kRegP = 21, kRegD = 22, kRegI = 23, kRegPositionOffset = 31, kRegMode = 33,
  kRegTorqueEnable = 40, kRegAcceleration = 41, kRegGoalPosition = 42, kRegGoalTime = 44, kRegGoalSpeed = 46,
  kRegTorqueLimit = 48, kRegLock = 55,
  kRegPresentPosition = 56, kRegPresentSpeed = 58, kRegPresentLoad = 60, kRegPresentVoltage = 62,
  kRegPresentTemp = 63, kRegStatus = 65, kRegMoving = 66, kRegPresentCurrent = 69,
};

struct RegInfo {
  std::uint8_t addr;
  std::string_view name;
  std::uint8_t size;
  bool writable;
  bool eeprom;
  int sign_bit;  // -1 = unsigned
};
/// Register table (same entries as sts.REGISTERS). nullptr if unknown.
const RegInfo* reg_info(std::uint8_t addr);
std::span<const RegInfo> all_registers();

std::uint8_t checksum(std::span<const std::uint8_t> body);
Bytes packet(std::uint8_t id, std::uint8_t instr, std::span<const std::uint8_t> params = {});

/// Sign-magnitude decode/encode (sign_bit < 0 = plain unsigned).
int decode(std::uint32_t raw, int sign_bit);
std::uint32_t encode(int value, int sign_bit);
void put_u16(Bytes& out, std::uint16_t v);
inline std::uint16_t get_u16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }

struct StatusPacket {
  std::uint8_t id = 0;
  std::uint8_t error = 0;
  Bytes params;
};

/// Incremental parser for servo->host packets: feed bytes, pop complete, checksum-valid packets.
/// Garbage and bad-checksum frames are skipped (counted in `dropped`).
class StatusParser {
 public:
  void feed(std::span<const std::uint8_t> data);
  std::optional<StatusPacket> pop();
  void clear() { buf_.clear(); }
  std::size_t dropped = 0;

 private:
  Bytes buf_;
};

}  // namespace johnny::sts
