#pragma once
// Byte-level emulation of a bus of STS3215s (port of johnny-studio's sts.MockSerial): register files plus a
// first-order motion model. The real protocol code runs against it on the Mac (--mock) and in the tests.
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <set>

#include "bus/sts_protocol.h"
#include "hw/serial_port.h"

namespace johnny::sts {

struct MockServo {
  explicit MockServo(std::uint8_t id, double start_ticks = 2048.0);
  void step(double dt);
  void write(std::uint8_t addr, std::span<const std::uint8_t> data);
  std::array<std::uint8_t, 256> mem{};
  double pos = 2048.0;  ///< ticks, unwrapped
  double vel = 0.0;     ///< ticks/s
  double temp = 30.0;
  double external_load = 0.0;  ///< tests: extra load (0.1 % units) reported in present_load
};

class MockStsPort final : public SerialPort {
 public:
  struct Options {
    bool model_wire_time = true;    ///< replies become readable after the bytes would have crossed a 1 Mbaud wire
    double baud = 1'000'000.0;
    Nanos turnaround = 150'000;     ///< USB + servo turnaround per transaction
  };
  explicit MockStsPort(const std::set<std::uint8_t>& ids);
  MockStsPort(const std::set<std::uint8_t>& ids, Options opt);

  void write(std::span<const std::uint8_t> data) override;
  std::size_t read(std::span<std::uint8_t> buf, Nanos deadline) override;
  void flush_input() override;

  // test hooks
  void set_silent(std::uint8_t id, bool silent);            ///< servo present but never answers
  void inject_late_bytes(std::span<const std::uint8_t> b);  ///< arrive just after the next request
  MockServo* servo(std::uint8_t id);
  std::size_t writes_seen() const { return writes_; }

 private:
  void reply(std::uint8_t id, std::span<const std::uint8_t> params);
  void advance_motion();

  Options opt_;
  std::mutex mu_;
  std::map<std::uint8_t, MockServo> servos_;
  std::set<std::uint8_t> silent_;
  struct Pending {
    Nanos at;
    std::uint8_t byte;
  };
  std::vector<Pending> rx_;
  Bytes late_;
  Nanos t_last_ = 0;
  Nanos wire_free_ = 0;
  std::size_t writes_ = 0;
};

}  // namespace johnny::sts
