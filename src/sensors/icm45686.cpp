#include "sensors/icm45686.h"

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <thread>

namespace johnny {
namespace {
constexpr double kG = 9.80665;
int s16(std::uint8_t lo, std::uint8_t hi) {
  int v = lo | (hi << 8);
  return v & 0x8000 ? v - 65536 : v;
}
}  // namespace

double Icm45686::accel_lsb(int fs) {
  static constexpr double g[] = {32, 16, 8, 4, 2};
  if (fs < 0 || fs > 4) throw std::invalid_argument("accel_fs_sel");
  return g[fs] / 32768.0 * kG;
}
double Icm45686::gyro_lsb(int fs) {
  static constexpr double dps[] = {4000, 2000, 1000, 500, 250};
  if (fs < 0 || fs > 4) throw std::invalid_argument("gyro_fs_sel");
  return dps[fs] / 32768.0 * std::numbers::pi / 180.0;
}

ImuRaw Icm45686::decode(const std::array<std::uint8_t, 14>& b, bool little, double acc_lsb, double gyr_lsb) {
  std::array<int, 7> v{};
  for (int i = 0; i < 7; ++i) v[i] = little ? s16(b[2 * i], b[2 * i + 1]) : s16(b[2 * i + 1], b[2 * i]);
  ImuRaw r;
  for (int k = 0; k < 3; ++k) {
    r.accel[k] = v[k] * acc_lsb;
    r.gyro[k] = v[3 + k] * gyr_lsb;
  }
  r.temp_c = v[6] / 128.0 + 25.0;
  return r;
}

Icm45686::Icm45686(std::unique_ptr<I2cDevice> dev) : Icm45686(std::move(dev), Options{}) {}

Icm45686::Icm45686(std::unique_ptr<I2cDevice> dev, Options opt)
    : dev_(std::move(dev)), acc_lsb_(accel_lsb(opt.accel_fs_sel)), gyr_lsb_(gyro_lsb(opt.gyro_fs_sel)) {
  who_ = dev_->read_reg8(kWhoAmI);
  if (who_ != kWhoAmIValue)
    throw std::runtime_error("ICM-45686: WHO_AM_I = " + std::to_string(who_) + ", expected 0xE9");
  dev_->write_reg8(kAccelConfig0, static_cast<std::uint8_t>((opt.accel_fs_sel << 4) | opt.odr_code));
  dev_->write_reg8(kGyroConfig0, static_cast<std::uint8_t>((opt.gyro_fs_sel << 4) | opt.odr_code));
  dev_->write_reg8(kPwrMgmt0, 0x0F);  // accel + gyro low-noise mode
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  std::array<std::uint8_t, 14> b{};
  dev_->read_regs(0x00, b);
  auto err = [&](bool le) { return std::abs(norm(decode(b, le, acc_lsb_, gyr_lsb_).accel) - kG); };
  little_ = err(true) <= err(false);
}

bool Icm45686::read(ImuRaw& out) {
  std::array<std::uint8_t, 14> b{};
  try {
    dev_->read_regs(0x00, b);
  } catch (const std::exception&) {
    return false;
  }
  out = decode(b, little_, acc_lsb_, gyr_lsb_);
  out.t = now_ns();
  return true;
}

}  // namespace johnny
