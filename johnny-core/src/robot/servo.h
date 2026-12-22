#pragma once
// Servo: one Feetech STS3215 on the bus. Holds the values cached from the last batched read (the JointBus does the
// SYNC_READ / SYNC_WRITE batching once per tick); direct register access is for service tools, never the RT loop.
#include <cstdint>
#include <cstdlib>

#include "bus/sts_bus.h"

namespace johnny {

class Servo {
 public:
  static constexpr int kMissLimit = 5;  ///< consecutive missed reads before the servo counts as offline
  // Slow-read plausibility (real robot 2026-12-22: one slow reply said 62 C on a servo that read 34 C before and
  // after). A servo can't warm or cool this much between two round-robin reads (~0.2-0.5 s apart), so a reply whose
  // temperature jumps more than kMaxTempJumpC is a read error: the whole reply is dropped (load / status from the
  // same frame are just as suspect) and counted. A new level is accepted once kTempConfirm consecutive replies
  // agree with each other (within kMaxTempJumpC), so a real step (e.g. a mock or a re-plugged servo) is not lost.
  static constexpr int kMaxTempJumpC = 5, kTempConfirm = 3, kMaxTempC = 100;

  Servo(int id, sts::StsBus* bus) : id_(id), bus_(bus) {}

  int id() const { return id_; }

  // ---- cached state (raw servo units; Joint converts to MJCF radians)
  int presentTicks() const { return ticks_; }
  int presentSpeedRaw() const { return speed_; }     ///< steps/s, signed (servo frame)
  double load() const { return load_; }             ///< fraction of max torque, signed (servo frame)
  double voltage() const { return voltage_; }       ///< V
  int temperature() const { return temp_; }         ///< deg C (last plausible slow read)
  int status() const { return status_; }            ///< STS status bits (0 = ok)
  double current() const { return current_; }       ///< A
  bool moving() const { return moving_; }
  Nanos lastUpdate() const { return t_fast_; }
  bool hasReading() const { return t_fast_ != 0; }
  int misses() const { return misses_; }
  bool online() const { return hasReading() && misses_ < kMissLimit; }
  bool fault() const { return !online() || status_ != 0; }
  bool torqueEnabled() const { return torque_; }  ///< as last commanded
  std::uint32_t slowSeq() const { return slow_seq_; }        ///< accepted slow reads (increments per new sample)
  std::uint32_t slowErrors() const { return slow_errors_; }  ///< slow replies dropped as implausible
  int lastRejectedTemp() const { return rej_temp_; }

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
  /// p = 11 bytes from register 60 (load .. current). Returns false if the reply was dropped as implausible.
  bool applySlow(const std::uint8_t* p) {
    const int t = p[3];
    bool bad = t > kMaxTempC;
    if (!bad && slow_seq_ > 0 && std::abs(t - temp_) > kMaxTempJumpC) {
      // a jump: plausible only if it persists (kTempConfirm consecutive replies agreeing with each other)
      pend_n_ = (pend_n_ > 0 && std::abs(t - pend_t_) <= kMaxTempJumpC) ? pend_n_ + 1 : 1;
      pend_t_ = t;
      bad = pend_n_ < kTempConfirm;
    }
    if (bad) {
      ++slow_errors_;
      rej_temp_ = t;
      return false;
    }
    pend_n_ = 0;
    load_ = sts::decode(sts::get_u16(p), 10) / 1000.0;
    voltage_ = p[2] / 10.0;
    temp_ = t;
    status_ = p[5];
    moving_ = p[6] != 0;
    current_ = sts::decode(sts::get_u16(p + 9), 15) * 0.0065;
    ++slow_seq_;
    return true;
  }
  void markMissed() { ++misses_; }
  void noteTorque(bool on) { torque_ = on; }

 private:
  int id_;
  sts::StsBus* bus_;
  int ticks_ = 0, speed_ = 0, temp_ = 0, status_ = 0, misses_ = 0;
  int pend_t_ = 0, pend_n_ = 0, rej_temp_ = 0;
  std::uint32_t slow_seq_ = 0, slow_errors_ = 0;
  double load_ = 0, voltage_ = 0, current_ = 0;
  bool moving_ = false, torque_ = false;
  Nanos t_fast_ = 0;
};

}  // namespace johnny
