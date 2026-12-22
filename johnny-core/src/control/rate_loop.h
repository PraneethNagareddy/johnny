#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "core/clock.h"

namespace johnny {

/// Fixed-bin latency histogram (10 us bins up to 100 ms, overflow bin). No allocation after construction.
class LatencyHist {
 public:
  static constexpr Nanos kBin = 10'000;
  static constexpr int kBins = 10'000;
  LatencyHist() : bins_(kBins + 1, 0) {}
  void record(Nanos d);
  void reset();
  std::uint64_t count() const { return n_; }
  double mean_us() const { return n_ ? ns_to_us(sum_) / static_cast<double>(n_) : 0.0; }
  double max_us() const { return ns_to_us(max_); }
  double min_us() const { return n_ ? ns_to_us(min_) : 0.0; }
  double percentile_us(double p) const;  ///< upper edge of the bin holding the p-quantile (p in 0..1)
  std::string summary() const;           ///< "mean 1.2 p50 1.1 p99 2.0 max 3.1 ms"

 private:
  std::vector<std::uint64_t> bins_;
  std::uint64_t n_ = 0;
  Nanos sum_ = 0, max_ = 0, min_ = 0;
};

/// Fixed-rate scheduler with absolute deadlines. wait() sleeps to the next tick; a tick that starts later than
/// `overrun_slack` after its deadline counts as an overrun, and the schedule re-phases instead of bursting.
class RateLoop {
 public:
  explicit RateLoop(double hz, Nanos overrun_slack = 2'000'000);
  /// Sleep until the next tick. Returns the tick's scheduled time.
  Nanos wait();
  Nanos period() const { return period_; }
  std::uint64_t ticks() const { return ticks_; }
  std::uint64_t overruns() const { return overruns_; }
  std::uint64_t consecutive_overruns() const { return consec_; }
  const LatencyHist& period_hist() const { return period_hist_; }  ///< actual start-to-start period
  const LatencyHist& wake_late_hist() const { return late_hist_; }   ///< wake-up lateness vs deadline
  void reset_stats();

 private:
  Nanos period_, slack_, next_ = 0, last_start_ = 0;
  std::uint64_t ticks_ = 0, overruns_ = 0, consec_ = 0;
  LatencyHist period_hist_, late_hist_;
};

}  // namespace johnny
