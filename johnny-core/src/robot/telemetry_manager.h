#pragma once
// TelemetryManager: transports JohnnyState and alerts out of the robot. The RT thread push()es one JohnnyState per
// tick into a lock-free queue (never blocks; a full queue drops and counts). A telemetry thread drains it and hands
// every state and every alert to the sinks: console, binary/CSV log, later the Studio WebSocket/UART link and the
// ROS 2 node. Sinks decimate themselves (e.g. Studio at 20 Hz) and are only ever called from the telemetry thread.
#include <atomic>
#include <cstdio>
#include <string>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "alerts/alert_bus.h"
#include "core/mpsc_queue.h"
#include "core/seqlock.h"
#include "robot/johnny_state.h"

namespace johnny {

class TelemetrySink {
 public:
  virtual ~TelemetrySink() = default;
  virtual void onState(const JohnnyState& s) = 0;
  virtual void onAlert(const Alert&) {}
  virtual void flush() {}
};

class TelemetryManager {
 public:
  explicit TelemetryManager(AlertBus* alerts, std::size_t queue_capacity = 256);
  ~TelemetryManager();

  void addSink(std::shared_ptr<TelemetrySink> sink);  ///< before start()
  void start();
  void stop();  ///< drains everything still queued, then flushes the sinks

  /// RT thread: lock-free, non-blocking.
  bool push(const JohnnyState& s) noexcept;
  /// Any thread: the most recent state pushed.
  JohnnyState latest() const { return latest_.load(); }
  std::size_t dropped() const { return states_.dropped() + alerts_q_.dropped(); }

  /// Drain on the calling thread (tests / threadless tools).
  void pump();

 private:
  void run();
  MpscQueue<JohnnyState> states_;
  MpscQueue<Alert> alerts_q_;
  Seqlock<JohnnyState> latest_;
  std::vector<std::shared_ptr<TelemetrySink>> sinks_;
  Subscription alert_sub_;
  std::atomic<bool> running_{false};
  std::atomic<std::uint32_t> wake_{0};
  std::mutex pump_mu_;
  std::thread th_;
};

/// Prints a one-screen summary every `period_s`.
class ConsoleSink final : public TelemetrySink {
 public:
  explicit ConsoleSink(double period_s = 1.0) : period_(s_to_ns(period_s)) {}
  void onState(const JohnnyState& s) override;
  void onAlert(const Alert& a) override;

 private:
  Nanos period_, next_ = 0;
};

/// One CSV row per tick: timing (t, t_obs, t_write, loop phases), posture, IMU, battery, q / target per joint.
class CsvLogSink final : public TelemetrySink {
 public:
  explicit CsvLogSink(const std::string& path);
  ~CsvLogSink() override;
  void onState(const JohnnyState& s) override;
  void onAlert(const Alert& a) override;
  void flush() override;

 private:
  std::FILE* f_ = nullptr;
  std::FILE* alerts_ = nullptr;
  Nanos t0_ = 0;
};

}  // namespace johnny
