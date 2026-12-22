#include "robot/telemetry_manager.h"

#include <cstdio>
#include <stdexcept>

#include "control/safety.h"

namespace johnny {

TelemetryManager::TelemetryManager(AlertBus* alerts, std::size_t cap) : states_(cap), alerts_q_(256) {
  if (alerts)
    alert_sub_ = alerts->subscribe_all([this](const Alert& a) {
      alerts_q_.push(a);
      wake_.fetch_add(1, std::memory_order_release);
      wake_.notify_one();
    });
}

TelemetryManager::~TelemetryManager() {
  stop();
  alert_sub_.reset();
}

void TelemetryManager::addSink(std::shared_ptr<TelemetrySink> sink) { sinks_.push_back(std::move(sink)); }

bool TelemetryManager::push(const JohnnyState& s) noexcept {
  latest_.store(s);
  bool ok = states_.push(s);
  wake_.fetch_add(1, std::memory_order_release);
  wake_.notify_one();
  return ok;
}

void TelemetryManager::pump() {
  std::lock_guard lk(pump_mu_);
  while (auto a = alerts_q_.pop())
    for (auto& s : sinks_) s->onAlert(*a);
  while (auto st = states_.pop())
    for (auto& s : sinks_) s->onState(*st);
}

void TelemetryManager::start() {
  if (running_.exchange(true)) return;
  th_ = std::thread([this] { run(); });
}

void TelemetryManager::stop() {
  if (!running_.exchange(false)) return;
  wake_.fetch_add(1, std::memory_order_release);
  wake_.notify_one();
  if (th_.joinable()) th_.join();
  pump();
  for (auto& s : sinks_) s->flush();
}

void TelemetryManager::run() {
  while (running_.load(std::memory_order_acquire)) {
    std::uint32_t seen = wake_.load(std::memory_order_acquire);
    pump();
    wake_.wait(seen, std::memory_order_acquire);
  }
}

// ------------------------------------------------------------------ sinks
void ConsoleSink::onState(const JohnnyState& s) {
  if (s.t < next_) return;
  next_ = s.t + period_;
  int online = 0, enabled = 0;
  for (int j = 0; j < kNumJoints; ++j) {
    enabled += s.enabled[j];
    online += s.online[j];
  }
  std::printf(
      "[tick %6llu] %s/%s/%s skill=%s | joints %d/%d | tilt %.1f yaw %.1f deg | batt %.2f V %.2f A %.0f%% | "
      "read %.2f write %.2f slow %.2f ms period %.2f ms overruns %u | %s\n",
      static_cast<unsigned long long>(s.tick), std::string(to_string(s.posture)).c_str(),
      std::string(to_string(s.motion)).c_str(), std::string(to_string(s.health)).c_str(),
      s.active_skill[0] ? s.active_skill.data() : "-", online, enabled, s.tilt_deg, s.imu.yaw * 57.29578,
      s.battery.voltage, s.battery.current, s.battery.level, s.read_us / 1e3, s.write_us / 1e3, s.slow_us / 1e3,
      s.period_us / 1e3, s.overruns, flags_to_string(s.safety_flags).c_str());
  std::fflush(stdout);
}

void ConsoleSink::onAlert(const Alert& a) {
  std::printf("ALERT %-8s %-16s [%s] %s\n", std::string(to_string(a.severity)).c_str(),
              std::string(to_string(a.type)).c_str(), a.source.data(), a.text.data());
  std::fflush(stdout);
}

CsvLogSink::CsvLogSink(const std::string& path) {
  f_ = std::fopen(path.c_str(), "w");
  if (!f_) throw std::runtime_error("cannot write " + path);
  alerts_ = std::fopen((path + ".alerts.csv").c_str(), "w");
  std::fprintf(f_, "tick,t_s,obs_to_write_us,read_us,compute_us,write_us,slow_us,period_us,overruns,posture,motion,"
                   "health,flags,tilt_deg,gx,gy,gz,wx,wy,wz,yaw,batt_v,batt_a,batt_pct");
  for (int j = 0; j < kNumJoints; ++j) std::fprintf(f_, ",q%d", j);
  for (int j = 0; j < kNumJoints; ++j) std::fprintf(f_, ",dq%d", j);
  for (int j = 0; j < kNumJoints; ++j) std::fprintf(f_, ",tgt%d", j);
  for (int j = 0; j < kNumJoints; ++j) std::fprintf(f_, ",temp%d", j);
  for (int j = 0; j < kNumJoints; ++j) std::fprintf(f_, ",status%d", j);
  for (int j = 0; j < kNumJoints; ++j) std::fprintf(f_, ",slowerr%d", j);
  std::fprintf(f_, "\n");
  if (alerts_) std::fprintf(alerts_, "t_ns,type,severity,source,joint,servo_id,value,text\n");
}

CsvLogSink::~CsvLogSink() {
  if (f_) std::fclose(f_);
  if (alerts_) std::fclose(alerts_);
}

void CsvLogSink::onState(const JohnnyState& s) {
  if (!t0_) t0_ = s.t;
  const auto& i = s.imu;
  std::fprintf(f_, "%llu,%.6f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%u,%s,%s,%s,%u,%.3f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.3f,%.3f,%.1f",
               static_cast<unsigned long long>(s.tick), ns_to_s(s.t - t0_),
               s.t_write > s.t_obs ? ns_to_us(s.t_write - s.t_obs) : 0.0, s.read_us, s.compute_us, s.write_us,
               s.slow_us, s.period_us, s.overruns, std::string(to_string(s.posture)).c_str(),
               std::string(to_string(s.motion)).c_str(), std::string(to_string(s.health)).c_str(), s.safety_flags,
               s.tilt_deg, i.gravity_b[0], i.gravity_b[1], i.gravity_b[2], i.gyro_b[0], i.gyro_b[1], i.gyro_b[2],
               i.yaw, s.battery.voltage, s.battery.current, s.battery.level);
  for (double v : s.q) std::fprintf(f_, ",%.5f", v);
  for (double v : s.dq) std::fprintf(f_, ",%.4f", v);
  for (double v : s.target) std::fprintf(f_, ",%.5f", v);
  for (auto v : s.temp_c) std::fprintf(f_, ",%d", static_cast<int>(v));
  for (auto v : s.servo_status) std::fprintf(f_, ",%u", static_cast<unsigned>(v));
  for (auto v : s.slow_errors) std::fprintf(f_, ",%u", static_cast<unsigned>(v));
  std::fprintf(f_, "\n");
}

void CsvLogSink::onAlert(const Alert& a) {
  if (!alerts_) return;
  std::fprintf(alerts_, "%lld,%s,%s,%s,%d,%d,%.4f,\"%s\"\n", static_cast<long long>(a.t),
               std::string(to_string(a.type)).c_str(), std::string(to_string(a.severity)).c_str(), a.source.data(),
               a.joint, a.servo_id, a.value, a.text.data());
}

void CsvLogSink::flush() {
  if (f_) std::fflush(f_);
  if (alerts_) std::fflush(alerts_);
}

}  // namespace johnny
