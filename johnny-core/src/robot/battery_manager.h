#pragma once
// BatteryManager: 3S1P 21700 Li-ion pack state from the VoltageSensor.
//  * level: OCV-curve estimate with IR-drop compensation (V_ocv = V + I * R_internal), smoothed
//  * low / critical flags with hysteresis and a hold time (short sag under load is ignored)
//  * charging / discharging from the current sign (+ = discharging), with a dead band
// Raises LowBattery, CriticalBattery, BatteryCutoff, BatteryOk, Charging, ChargingStopped on the AlertBus
// (edge-triggered). The battery CUTOFF protection itself lives in the RT safety layer, not here.
#include <atomic>
#include <thread>

#include "alerts/alert_bus.h"
#include "core/seqlock.h"
#include "robot/voltage_sensor.h"

namespace johnny {

struct BatteryStatus {
  Nanos t = 0;
  bool ok = false;  ///< a fresh reading exists
  double voltage = 0, current = 0, power = 0;
  double level = 0;  ///< 0..100 %
  bool discharging = false, charging = false, low = false, critical = false, cutoff = false;
};

class BatteryManager {
 public:
  struct Options {
    int cells = 3;
    double r_internal_ohm = 0.12;  ///< pack + wiring; tune on the robot
    double low_v = 10.8, low_clear_v = 11.0;
    double critical_v = 10.2, critical_clear_v = 10.5;
    double cutoff_v = 9.6;
    double hold_s = 1.0;              ///< a threshold must be crossed this long
    double current_deadband_a = 0.05;
    double level_tau_s = 5.0;         ///< smoothing of the level estimate
    double poll_hz = 10.0;
  };
  BatteryManager(VoltageSensor& sensor, AlertBus* alerts, Options opt);
  BatteryManager(VoltageSensor& sensor, AlertBus* alerts) : BatteryManager(sensor, alerts, Options{}) {}
  ~BatteryManager();

  void start();  ///< poll thread at poll_hz
  void stop();
  /// One update from a reading (the poll thread calls this; tests call it directly).
  void update(const PowerReading& r, double dt);

  BatteryStatus status() const;  ///< lock-free snapshot
  bool isDischarging() const { return status().discharging; }
  bool isCharging() const { return status().charging; }
  double batteryLevelEstimate() const { return status().level; }
  bool isLowBattery() const { return status().low; }
  bool isCriticallyLowBattery() const { return status().critical; }

  /// Per-cell open-circuit voltage -> state of charge (0..100), piecewise linear.
  static double cell_ocv_to_level(double v_cell);

 private:
  void run();
  VoltageSensor& sensor_;
  AlertBus* alerts_;
  Options opt_;
  BatteryStatus st_;
  bool level_init_ = false;
  double low_t_ = 0, crit_t_ = 0, cut_t_ = 0, low_clear_t_ = 0, crit_clear_t_ = 0;
  EdgeTrigger chg_edge_;
  Seqlock<BatteryStatus> out_;
  std::atomic<bool> running_{false};
  std::thread th_;
};

}  // namespace johnny
