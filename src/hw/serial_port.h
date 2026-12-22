#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "core/clock.h"

namespace johnny {

/// Byte stream to a half-duplex bus adapter. Implemented by PosixSerialPort (real) and MockStsPort (mock bus).
class SerialPort {
 public:
  virtual ~SerialPort() = default;
  /// Write all bytes. Throws std::runtime_error on I/O failure (adapter unplugged).
  virtual void write(std::span<const std::uint8_t> data) = 0;
  /// Read up to buf.size() bytes, waiting no later than `deadline` (CLOCK_MONOTONIC ns) for the first one.
  /// Returns the number read (0 = deadline passed).
  virtual std::size_t read(std::span<std::uint8_t> buf, Nanos deadline) = 0;
  /// Throw away anything already received.
  virtual void flush_input() = 0;
};

/// Opens a tty at an arbitrary baud (1 Mbaud for STS). Linux: also requests ASYNC_LOW_LATENCY.
std::unique_ptr<SerialPort> open_posix_serial(const std::string& path, int baud);

}  // namespace johnny
