#include "control/rate_loop.h"

#include <algorithm>
#include <cstdio>

namespace johnny {

void LatencyHist::record(Nanos d) {
  if (d < 0) d = 0;
  int b = static_cast<int>(std::min<Nanos>(d / kBin, kBins));
  ++bins_[b];
  if (n_ == 0 || d < min_) min_ = d;
  if (d > max_) max_ = d;
  sum_ += d;
  ++n_;
}

void LatencyHist::reset() {
  std::fill(bins_.begin(), bins_.end(), 0);
  n_ = 0;
  sum_ = max_ = min_ = 0;
}

double LatencyHist::percentile_us(double p) const {
  if (n_ == 0) return 0;
  auto want = static_cast<std::uint64_t>(p * static_cast<double>(n_ - 1)) + 1;
  std::uint64_t acc = 0;
  for (int b = 0; b <= kBins; ++b) {
    acc += bins_[b];
    if (acc >= want) return std::min(ns_to_us((b + 1) * kBin), max_us());
  }
  return max_us();
}

std::string LatencyHist::summary() const {
  char s[128];
  std::snprintf(s, sizeof s, "mean %.2f p50 %.2f p99 %.2f max %.2f ms (n=%llu)", mean_us() / 1e3,
                percentile_us(0.5) / 1e3, percentile_us(0.99) / 1e3, max_us() / 1e3,
                static_cast<unsigned long long>(n_));
  return s;
}

RateLoop::RateLoop(double hz, Nanos overrun_slack) : period_(s_to_ns(1.0 / hz)), slack_(overrun_slack) {}

Nanos RateLoop::wait() {
  Nanos now = now_ns();
  if (next_ == 0) next_ = now;
  if (now > next_ + slack_) {  // overran: the previous tick ended after this one was due
    ++overruns_;
    ++consec_;
    next_ = now;  // re-phase
  } else {
    consec_ = 0;
    sleep_until_ns(next_);
  }
  Nanos start = now_ns();
  late_hist_.record(start - next_);
  if (last_start_) period_hist_.record(start - last_start_);
  last_start_ = start;
  Nanos tick = next_;
  next_ += period_;
  ++ticks_;
  return tick;
}

void RateLoop::reset_stats() {
  period_hist_.reset();
  late_hist_.reset();
  overruns_ = 0;
}

}  // namespace johnny
