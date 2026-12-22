#include "sensors/ina226.h"

#include <array>

namespace johnny {

Ina226::Ina226(std::unique_ptr<I2cDevice> dev, double shunt_ohm) : dev_(std::move(dev)), shunt_(shunt_ohm) {
  std::uint8_t b[3]{0x00, kConfig >> 8, kConfig & 0xFF};
  dev_->write(b);
}

std::uint16_t Ina226::reg(std::uint8_t r) {
  std::array<std::uint8_t, 2> b{};
  dev_->read_regs(r, b);
  return static_cast<std::uint16_t>((b[0] << 8) | b[1]);
}

bool Ina226::read(PowerReading& out) {
  try {
    double sh = shunt_volts(reg(0x01));
    out.bus_v = bus_volts(reg(0x02));
    out.current_a = sh / shunt_;
    out.power_w = out.bus_v * out.current_a;
    out.t = now_ns();
    out.ok = true;
    return true;
  } catch (const std::exception&) {
    out.ok = false;
    return false;
  }
}

}  // namespace johnny
