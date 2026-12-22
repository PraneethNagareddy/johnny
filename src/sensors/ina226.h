#pragma once
// TI INA226 power monitor. Current is computed from the shunt-voltage register (2.5 uV/LSB), so no calibration
// register is needed (same approach as johnny-studio). Registers are big-endian.
#include <cstdint>
#include <memory>

#include "hw/i2c.h"
#include "sensors/imu.h"

namespace johnny {

class Ina226 final : public PowerDevice {
 public:
  static constexpr std::uint16_t kConfig = 0x4527;  ///< avg 16, 1.1 ms conversions, shunt + bus continuous
  Ina226(std::unique_ptr<I2cDevice> dev, double shunt_ohm);
  bool read(PowerReading& out) override;

  static double shunt_volts(std::uint16_t raw) { return static_cast<std::int16_t>(raw) * 2.5e-6; }
  static double bus_volts(std::uint16_t raw) { return raw * 1.25e-3; }

 private:
  std::uint16_t reg(std::uint8_t r);
  std::unique_ptr<I2cDevice> dev_;
  double shunt_;
};

}  // namespace johnny
