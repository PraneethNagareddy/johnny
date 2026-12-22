#include "robot/battery_manager.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace johnny {

double BatteryManager::cell_ocv_to_level(double v) {
  // typical 21700 Li-ion (NMC) resting OCV curve
  static constexpr std::pair<double, double> pts[] = {{3.00, 0},  {3.30, 5},  {3.50, 10}, {3.60, 20},
                                                      {3.70, 35}, {3.75, 45}, {3.80, 55}, {3.85, 62},
                                                      {3.90, 70}, {4.00, 82}, {4.10, 92}, {4.20, 100}};
  if (v <= pts[0].first) return 0;
  for (std::size_t i = 1; i < std::size(pts); ++i)
    if (v <= pts[i].first) {
      double u = (v - pts[i - 1].first) / (pts[i].first - pts[i - 1].first);
      return pts[i - 1].second + u * (pts[i].second - pts[i - 1].second);
    }
  return 100;
}

BatteryManager::BatteryManager(VoltageSensor& sensor, AlertBus* alerts, Options opt)
    : sensor_(sensor), alerts_(alerts), opt_(opt) {}

BatteryManager::~BatteryManager() { stop(); }

void BatteryManager::update(const PowerReading& r, double dt) {
  auto alert = [&](AlertType t, Severity s, const char* txt) {
    if (!alerts_) return;
    char buf[64];
    std::snprintf(buf, sizeof buf, "%s: %.2f V %.2f A %.0f %%", txt, st_.voltage, st_.current, st_.level);
    alerts_->publish(Alert::make(t, s, "battery", buf, st_.voltage));
  };
  st_.ok = r.ok;
  if (!r.ok) {
    out_.store(st_);
    return;
  }
  st_.t = r.t;
  st_.voltage = r.bus_v;
  st_.current = r.current_a;
  st_.power = r.power_w;

  // level: IR-compensated OCV, first-order smoothing
  double ocv_cell = (r.bus_v + r.current_a * opt_.r_internal_ohm) / opt_.cells;
  double lvl = cell_ocv_to_level(ocv_cell);
  if (!level_init_) {
    st_.level = lvl;
    level_init_ = true;
  } else {
    double a = std::clamp(dt / opt_.level_tau_s, 0.0, 1.0);
    st_.level += a * (lvl - st_.level);
  }

  // charge direction with a dead band
  st_.discharging = r.current_a > opt_.current_deadband_a;
  bool charging = r.current_a < -opt_.current_deadband_a;
  st_.charging = charging;
  switch (chg_edge_.update(charging)) {
    case EdgeTrigger::Edge::Rising: alert(AlertType::Charging, Severity::Info, "charging"); break;
    case EdgeTrigger::Edge::Falling: alert(AlertType::ChargingStopped, Severity::Info, "charging stopped"); break;
    default: break;
  }

  // thresholds on the loaded voltage, with hold time and hysteresis
  const double v = r.bus_v;
  low_t_ = v < opt_.low_v ? low_t_ + dt : 0;
  crit_t_ = v < opt_.critical_v ? crit_t_ + dt : 0;
  cut_t_ = v < opt_.cutoff_v ? cut_t_ + dt : 0;
  low_clear_t_ = v > opt_.low_clear_v ? low_clear_t_ + dt : 0;
  crit_clear_t_ = v > opt_.critical_clear_v ? crit_clear_t_ + dt : 0;

  if (!st_.low && low_t_ >= opt_.hold_s) {
    st_.low = true;
    alert(AlertType::LowBattery, Severity::Warning, "battery low");
  }
  if (!st_.critical && crit_t_ >= opt_.hold_s) {
    st_.critical = true;
    alert(AlertType::CriticalBattery, Severity::Critical, "battery critical");
  }
  if (!st_.cutoff && cut_t_ >= opt_.hold_s) {
    st_.cutoff = true;
    alert(AlertType::BatteryCutoff, Severity::Critical, "battery cutoff");
  }
  if (st_.critical && crit_clear_t_ >= opt_.hold_s) {
    st_.critical = false;
    st_.cutoff = false;
  }
  if (st_.low && low_clear_t_ >= opt_.hold_s) {
    st_.low = false;
    alert(AlertType::BatteryOk, Severity::Info, "battery ok");
  }
  out_.store(st_);
}

BatteryStatus BatteryManager::status() const { return out_.load(); }

void BatteryManager::start() {
  if (running_.exchange(true)) return;
  th_ = std::thread([this] { run(); });
}

void BatteryManager::stop() {
  if (!running_.exchange(false)) return;
  if (th_.joinable()) th_.join();
}

void BatteryManager::run() {
  const Nanos period = s_to_ns(1.0 / opt_.poll_hz);
  Nanos next = now_ns();
  while (running_) {
    update(sensor_.read(), 1.0 / opt_.poll_hz);
    next += period;
    sleep_until_ns(std::max(next, now_ns()));
  }
}

}  // namespace johnny
