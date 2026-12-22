#pragma once
// Servo: one Feetech STS3215 on the bus. Holds the values cached from the last batched read (the JointBus does the
// SYNC_READ / SYNC_WRITE batching once per tick); direct register access is for service tools, never the RT loop.
#include <cstdint>

#include "bus/sts_bus.h"

namespace johnny {

class Servo {
 public:
  static constexpr int kMissLimit = 5;  ///< consecutive missed reads before the servo counts as offline

  Servo(int id, sts::StsBus* bus) : id_(id), bus_(bus) {}

  int id() const { return id_; }

  // ---- cached state (raw servo units; Joint converts to MJCF radians)
  int presentTicks() const { return ticks_; }
  int presentSpeedRaw() const { return speed_; }     ///< steps/s, signed (servo frame)
  double load() const { return load_; }             ///< fraction of max torque, signed (servo frame)
  double voltage() const { return voltage_; }       ///< V
  int temperature() const { return temp_; }         ///< deg C
  int status() const { return status_; }            ///< STS status bits (0 = ok)
  double current() const { return current_; }       ///< A
  bool moving() const { return moving_; }
  Nanos lastUpdate() const { return t_fast_; }
  bool hasReading() const { return t_fast_ != 0; }
  int misses() const { return misses_; }
  bool online() const { return hasReading() && misses_ < kMissLimit; }
  bool fault() const { return !online() || status_ != 0; }
  bool torqueEnabled() const { return torque_; }  ///< as last commanded

  // ---- direct access (blocking, service use)
  bool ping() { return bus_->ping(static_cast<std::uint8_t>(id_)); }
  int readRegister(std::uint8_t addr) { return bus_->read_reg(static_cast<std::uint8_t>(id_), addr); }
  void writeRegister(std::uint8_t addr, int value) { bus_->write_reg(static_cast<std::uint8_t>(id_), addr, value); }
  void setTorque(bool on) {
    writeRegister(sts::kRegTorqueEnable, on ? 1 : 0);
    torque_ = on;
  }

  // ---- batch hooks (JointBus only)
  void applyFast(int ticks, int speed, Nanos t) {
    ticks_ = ticks;
    speed_ = speed;
    t_fast_ = t;
    misses_ = 0;
  }
  /// p = 11 bytes from register 60 (load .. current)
  void applySlow(const std::uint8_t* p) {
    load_ = sts::decode(sts::get_u16(p), 10) / 1000.0;
    voltage_ = p[2] / 10.0;
    temp_ = p[3];
    status_ = p[5];
    moving_ = p[6] != 0;
    current_ = sts::decode(sts::get_u16(p + 9), 15) * 0.0065;
  }
  void markMissed() { ++misses_; }
  void noteTorque(bool on) { torque_ = on; }

 private:
  int id_;
  sts::StsBus* bus_;
  int ticks_ = 0, speed_ = 0, temp_ = 0, status_ = 0, misses_ = 0;
  double load_ = 0, voltage_ = 0, current_ = 0;
  bool moving_ = false, torque_ = false;
  Nanos t_fast_ = 0;
};

}  // namespace johnny
