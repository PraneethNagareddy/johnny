#pragma once
#include "core/clock.h"
#include "sensors/vec.h"

namespace johnny {

/// One IMU sample in the SENSOR frame, SI units.
struct ImuRaw {
  Nanos t = 0;
  Vec3 accel{0, 0, 0};  ///< m/s^2 (specific force: +z up at rest if the chip's z is up)
  Vec3 gyro{0, 0, 0};   ///< rad/s
  double temp_c = 0;
};

class ImuDevice {
 public:
  virtual ~ImuDevice() = default;
  /// Blocking read of the latest sample. Returns false on a transient error.
  virtual bool read(ImuRaw& out) = 0;
};

struct PowerReading {
  Nanos t = 0;
  bool ok = false;
  double bus_v = 0;
  double current_a = 0;  ///< + = discharging
  double power_w = 0;
};

class PowerDevice {
 public:
  virtual ~PowerDevice() = default;
  virtual bool read(PowerReading& out) = 0;
};

}  // namespace johnny
