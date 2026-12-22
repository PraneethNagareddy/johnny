#pragma once
// VoltageSensor: the INA226 on the battery path (bus voltage, current + = discharging, power).
#include <memory>

#include "sensors/imu.h"

namespace johnny {

class VoltageSensor {
 public:
  explicit VoltageSensor(std::unique_ptr<PowerDevice> dev) : dev_(std::move(dev)) {}
  bool available() const { return dev_ != nullptr; }
  /// Blocking I2C read (call from a non-RT thread). Returns the reading (ok=false on error / no device).
  PowerReading read() {
    PowerReading r;
    if (dev_) dev_->read(r);
    return r;
  }

 private:
  std::unique_ptr<PowerDevice> dev_;
};

}  // namespace johnny
