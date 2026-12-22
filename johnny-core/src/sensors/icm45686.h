#pragma once
// TDK ICM-45686 over I2C (register map as used by johnny-studio/agent/sensors.py, bank 0):
//   ACCEL_DATA_X..Z 0x00-0x05, GYRO_DATA_X..Z 0x06-0x0B, TEMP 0x0C-0x0D, PWR_MGMT0 0x10,
//   ACCEL_CONFIG0 0x1B, GYRO_CONFIG0 0x1C, WHO_AM_I 0x72 (= 0xE9)
// TODO(hardware): byte order is auto-detected at init (the order whose accel norm is ~1 g), as in Studio.
// TODO(hardware): confirm the ODR code against the datasheet (Studio uses 0x08 and labels it 400 Hz).
#include <array>
#include <cstdint>
#include <memory>

#include "hw/i2c.h"
#include "sensors/imu.h"

namespace johnny {

class Icm45686 final : public ImuDevice {
 public:
  static constexpr std::uint8_t kWhoAmI = 0x72, kWhoAmIValue = 0xE9;
  static constexpr std::uint8_t kPwrMgmt0 = 0x10, kAccelConfig0 = 0x1B, kGyroConfig0 = 0x1C;

  struct Options {
    int accel_fs_sel = 2;   ///< 0:32 1:16 2:8 3:4 4:2 g
    int gyro_fs_sel = 1;    ///< 0:4000 1:2000 2:1000 3:500 4:250 dps
    std::uint8_t odr_code = 0x08;
  };
  explicit Icm45686(std::unique_ptr<I2cDevice> dev);
  Icm45686(std::unique_ptr<I2cDevice> dev, Options opt);
  bool read(ImuRaw& out) override;
  std::uint8_t who_am_i() const { return who_; }
  bool little_endian() const { return little_; }

  /// Pure decode of the 14 data bytes (exposed for tests).
  static ImuRaw decode(const std::array<std::uint8_t, 14>& b, bool little, double acc_lsb, double gyr_lsb);
  static double accel_lsb(int fs_sel);  ///< m/s^2 per LSB
  static double gyro_lsb(int fs_sel);   ///< rad/s per LSB

 private:
  std::unique_ptr<I2cDevice> dev_;
  std::uint8_t who_ = 0;
  bool little_ = true;
  double acc_lsb_, gyr_lsb_;
};

}  // namespace johnny
