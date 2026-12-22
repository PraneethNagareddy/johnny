#include "sysid/sysid_signal.h"

#include <algorithm>
#include <cmath>

namespace johnny {

std::vector<std::string> SysidPlan::sanitize() {
  std::vector<std::string> notes;
  for (auto& s : steps)
    if (std::abs(s) > kMaxStep) {
      notes.push_back("step " + std::to_string(s) + " capped to " + std::to_string(std::copysign(kMaxStep, s)));
      s = std::copysign(kMaxStep, s);
    }
  if (chirp_amp > kMaxChirpAmp) notes.push_back("chirp amplitude capped to 0.15 rad"), chirp_amp = kMaxChirpAmp;
  if (chirp_f1 > kMaxChirpF1) notes.push_back("chirp f1 capped to 12 Hz"), chirp_f1 = kMaxChirpF1;
  chirp_amp = std::max(0.0, chirp_amp);
  if (std::abs(static_offset) > kMaxStep)
    notes.push_back("static offset capped"), static_offset = std::copysign(kMaxStep, static_offset);
  static_s = std::max(0.0, static_s);
  hold_s = std::max(0.2, hold_s);
  return notes;
}

double SysidPlan::duration() const {
  return 2 * settle_s + static_s + static_cast<double>(steps.size()) * 2 * hold_s + (chirp_amp > 0 ? chirp_s : 0);
}

double SysidPlan::max_abs_offset() const {
  double m = std::max(chirp_amp, std::abs(static_offset));
  for (double s : steps) m = std::max(m, std::abs(s));
  return m;
}

SysidPlan::Sample SysidPlan::at(double t) const {
  if (t < settle_s) return {0, "settle", 0};
  t -= settle_s;
  if (t < static_s) return {static_offset, "static", 0};
  t -= static_s;
  for (std::size_t i = 0; i < steps.size(); ++i) {
    if (t < hold_s) return {steps[i], "step", static_cast<int>(i)};
    t -= hold_s;
    if (t < hold_s) return {0, "step", static_cast<int>(i)};
    t -= hold_s;
  }
  if (chirp_amp > 0 && t < chirp_s) {
    const double ph = 2 * M_PI * (chirp_f0 * t + (chirp_f1 - chirp_f0) * t * t / (2 * chirp_s));
    const double tap = 0.5;
    double w = 1;
    if (t < tap) w = 0.5 - 0.5 * std::cos(M_PI * t / tap);
    else if (t > chirp_s - tap) w = 0.5 - 0.5 * std::cos(M_PI * (chirp_s - t) / tap);
    return {chirp_amp * w * std::sin(ph), "chirp", 0};
  }
  return {0, "settle", 0};
}

}  // namespace johnny
