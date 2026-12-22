#include <gtest/gtest.h>

#include <cmath>
#include <cstring>

#include "sysid/sysid_signal.h"

using namespace johnny;

TEST(Sysid, PlanSequenceCapsAndTaper) {
  SysidPlan p;
  p.static_offset = 0.2;
  EXPECT_DOUBLE_EQ(p.duration(), 2 * 1.0 + 3.0 + 6 * 2 * 1.0 + 10.0);
  EXPECT_EQ(p.at(0.5).offset, 0);
  EXPECT_STREQ(p.at(0.5).phase, "settle");
  EXPECT_STREQ(p.at(2.0).phase, "static");  // 3 s static hold (limb horizontal)
  EXPECT_DOUBLE_EQ(p.at(3.9).offset, 0.2);
  const double s0 = 4.0;                    // steps start
  EXPECT_DOUBLE_EQ(p.at(s0 + 0.5).offset, 0.1);
  EXPECT_DOUBLE_EQ(p.at(s0 + 1.5).offset, 0.0);
  EXPECT_DOUBLE_EQ(p.at(s0 + 4.5).offset, 0.3);
  EXPECT_DOUBLE_EQ(p.at(s0 + 8.5).offset, 0.6);   // the saturating steps
  EXPECT_DOUBLE_EQ(p.at(s0 + 10.5).offset, -0.6);
  const double c0 = s0 + 12;
  EXPECT_STREQ(p.at(c0 + 0.1).phase, "chirp");
  EXPECT_NEAR(p.at(c0).offset, 0.0, 1e-12);  // taper starts at 0
  double m = 0;
  for (double t = c0; t < c0 + 10; t += 0.001) m = std::max(m, std::abs(p.at(t).offset));
  EXPECT_NEAR(m, 0.1, 1e-3);
  EXPECT_STREQ(p.at(c0 + 10.5).phase, "settle");
  SysidPlan big;
  big.steps = {0.6, -1.0};
  big.chirp_amp = 0.4;
  big.chirp_f1 = 30;
  EXPECT_EQ(big.sanitize().size(), 3u);  // -1.0 step, chirp amplitude, f1 (0.6 is allowed)
  EXPECT_DOUBLE_EQ(big.max_abs_offset(), SysidPlan::kMaxStep);
  EXPECT_DOUBLE_EQ(big.chirp_f1, SysidPlan::kMaxChirpF1);
}
