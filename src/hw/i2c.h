#pragma once
#include <cstdint>
#include <memory>
#include <span>

namespace johnny {

/// One I2C slave. Implemented by the Linux i2c-dev driver and by test fakes.
class I2cDevice {
 public:
  virtual ~I2cDevice() = default;
  virtual void write(std::span<const std::uint8_t> data) = 0;
  /// Write then repeated-start read (register read). Throws std::runtime_error on NACK / bus error.
  virtual void write_read(std::span<const std::uint8_t> w, std::span<std::uint8_t> r) = 0;

  void write_reg8(std::uint8_t reg, std::uint8_t v) {
    std::uint8_t b[2]{reg, v};
    write(b);
  }
  std::uint8_t read_reg8(std::uint8_t reg) {
    std::uint8_t v = 0;
    write_read(std::span(&reg, 1), std::span(&v, 1));
    return v;
  }
  void read_regs(std::uint8_t reg, std::span<std::uint8_t> out) { write_read(std::span(&reg, 1), out); }
};

/// /dev/i2c-<bus>, slave `address`. Throws on non-Linux hosts or if the device cannot be opened.
std::unique_ptr<I2cDevice> open_i2c(int bus, int address);

}  // namespace johnny
