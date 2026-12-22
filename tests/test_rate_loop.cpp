#include <gtest/gtest.h>

#include "control/rate_loop.h"

using namespace johnny;

TEST(LatencyHist, Percentiles) {
  LatencyHist h;
  for (int i = 1; i <= 100; ++i) h.record(i * 100'000);  // 0.1 .. 10 ms
  EXPECT_EQ(h.count(), 100u);
  EXPECT_NEAR(h.mean_us(), 5050.0, 1e-6);
  EXPECT_NEAR(h.percentile_us(0.5), 5000.0, 20.0);
  EXPECT_NEAR(h.percentile_us(0.99), 9900.0, 20.0);
  EXPECT_NEAR(h.max_us(), 10000.0, 1e-6);
}

TEST(RateLoop, HoldsRateAndCountsOverruns) {
  RateLoop loop(200.0);  // 5 ms
  Nanos t0 = now_ns();
  for (int i = 0; i < 40; ++i) loop.wait();
  double elapsed = ns_to_s(now_ns() - t0);
  EXPECT_NEAR(elapsed, 39 * 0.005, 0.03);
  EXPECT_EQ(loop.overruns(), 0u);
  EXPECT_NEAR(loop.period_hist().mean_us(), 5000.0, 1500.0);
  sleep_until_ns(now_ns() + 20'000'000);  // a 20 ms stall
  loop.wait();
  EXPECT_EQ(loop.overruns(), 1u);
  loop.wait();
  EXPECT_EQ(loop.consecutive_overruns(), 0u);
}
