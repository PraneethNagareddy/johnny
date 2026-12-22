#pragma once
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "bus/sts_protocol.h"
#include "hw/serial_port.h"

namespace johnny::sts {

class StsError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct BusOptions {
  /// Max servos per SYNC_READ request. On the real bus (FE-URT + 17 STS3215 at 1 Mbaud, measured 2026-12-20 by
  /// johnny-studio) one 17-servo request lost the last replies in 30-70 % of reads; <= 14 never did.
  int sync_read_chunk = 9;
  /// SYNC_READ deadline = base + per_reply * n (USB turnaround dominates the base).
  Nanos sync_read_base_timeout = 3'000'000;
  Nanos sync_read_per_reply = 300'000;
  Nanos reply_timeout = 30'000'000;          ///< single READ/WRITE/PING
  Nanos eeprom_reply_timeout = 150'000'000;  ///< EEPROM writes reply late
  bool use_sync_read = true;                 ///< false: fall back to one READ per servo
};

struct BusStats {
  std::uint64_t requests = 0;
  std::uint64_t timeouts = 0;         ///< single requests that got no reply
  std::uint64_t missing_replies = 0;  ///< servos absent from a SYNC_READ
  std::uint64_t servo_errors = 0;     ///< replies with a non-zero error byte
};

/// One half-duplex STS bus. Not thread-safe: exactly one thread (the RT loop) owns it.
class StsBus {
 public:
  explicit StsBus(SerialPort& port, BusOptions opt = {});

  bool ping(std::uint8_t id);
  Bytes read(std::uint8_t id, std::uint8_t addr, std::uint8_t n);
  void write(std::uint8_t id, std::uint8_t addr, std::span<const std::uint8_t> data, Nanos timeout = 0);
  /// Register access by table entry: sign-magnitude decode; EEPROM registers are unlocked/re-locked.
  int read_reg(std::uint8_t id, std::uint8_t addr);
  void write_reg(std::uint8_t id, std::uint8_t addr, int value);

  /// SYNC_WRITE `n` bytes at `addr`: data holds ids.size()*n bytes, one record per id. No reply.
  void sync_write(std::uint8_t addr, std::uint8_t n, std::span<const std::uint8_t> ids,
                  std::span<const std::uint8_t> data);
  /// Read `n` bytes at `addr` from each id. out: ids.size()*n bytes; ok[i] set if servo i answered.
  /// Returns the number of servos that answered. Throws only on port failure.
  int sync_read(std::span<const std::uint8_t> ids, std::uint8_t addr, std::uint8_t n, std::span<std::uint8_t> out,
                std::span<bool> ok);

  std::vector<std::uint8_t> scan(std::uint8_t first = 0, std::uint8_t last = 253);

  const BusStats& stats() const { return stats_; }
  void set_stats(const BusStats& s) { stats_ = s; }  ///< bus owner only (Studio scan: missing IDs are not errors)
  const BusOptions& options() const { return opt_; }
  SerialPort& port() { return port_; }

 private:
  StatusPacket txrx(std::uint8_t id, std::uint8_t instr, std::span<const std::uint8_t> params, Nanos timeout);
  int sync_read_chunk(std::span<const std::uint8_t> ids, std::uint8_t addr, std::uint8_t n,
                      std::span<std::uint8_t> out, std::span<bool> ok);
  void send(std::span<const std::uint8_t> pkt);
  void drain();

  SerialPort& port_;
  BusOptions opt_;
  BusStats stats_;
  StatusParser parser_;
  Bytes tx_;
};

}  // namespace johnny::sts
