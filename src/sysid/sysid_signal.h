#pragma once
// Excitation for actuator system identification (ARCHITECTURE.md §15 item 4, FUTURE.md "sysid -> sim retrain").
// Offsets from the servo's start position, in rad:
//   settle_s at 0 | static hold at static_offset for static_s (the limb horizontal: load_pct -> torque calibration)
//   | for each step amplitude: +a for hold_s, 0 for hold_s | linear chirp f0 -> f1 over chirp_s with amplitude
//   chirp_amp (0.5 s cosine taper at both ends) | settle_s at 0
// The +-0.6 rad steps saturate speed / torque (johnny-rl's fitter needs them to separate kp, stall and speed).
#include <string>
#include <vector>

namespace johnny {

struct SysidPlan {
  std::vector<double> steps{0.1, -0.1, 0.3, -0.3, 0.6, -0.6};
  double hold_s = 1.0, settle_s = 1.0;
  double static_s = 3.0, static_offset = 0.0;
  double chirp_amp = 0.1, chirp_f0 = 0.2, chirp_f1 = 8.0, chirp_s = 10.0;
  static constexpr double kMaxStep = 0.65, kMaxChirpAmp = 0.15, kMaxChirpF1 = 12.0;
  /// Clamp to the safety caps; returns a note per change (printed by the tool).
  std::vector<std::string> sanitize();
  double duration() const;
  struct Sample {
    double offset = 0;
    const char* phase = "settle";  ///< settle / static / step / chirp
    int segment = 0;               ///< step index, or 0
  };
  Sample at(double t) const;
  double max_abs_offset() const;
};

}  // namespace johnny
