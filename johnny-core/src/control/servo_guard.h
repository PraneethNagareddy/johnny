#pragma once
// safety.servo_temperature_guard / safety.servo_overload_guard: per-joint servo protection in the RT layer.
//  temperature (servo temp_c from the slow round-robin read):
//    a joint counts as hot only after confirm_reads consecutive NEW slow-read samples (JohnnyState::slow_seq) at or
//    over limit_c (real robot 2026-12-22: one bad sample sat down a walking robot); implausible jumps are already
//    dropped by Servo::applySlow.
//    >= limit_c    -> kFlagServoHot + ServoOverheat (Critical) once per joint (re-armed limit_c - hyst_c);
//                     the SkillManager reacts to a hot LEG like a critical battery (stop first, then safe_sit)
//    >= shutdown_c -> ARM joints go limp (target = measured q: no holding torque). Legs are never limped here:
//                     that would collapse the robot; the STS3215's own protection is the last line.
//  overload (|load| = fraction of max torque, sustained):
//    >= overload_frac for overload_s -> kFlagServoOverload + ServoOverload (Warning) once (re-armed < clear_frac);
//    per GuardProfile of the active source: Ease (scripted gestures / holds) pulls the target to within backoff_rad
//    of the measured position, which bounds the stall torque; Alert (policies, sit / scoot / getup) only alerts;
//    Off disables. The duration comes from the profile (5 s for skills that saturate on purpose).
// No allocation; events go to a fixed buffer, the loop publishes them.
#include <array>
#include <cstdint>

#include "alerts/alert.h"
#include "control/safety.h"
#include "robot/johnny_state.h"

namespace johnny {

/// What the active source expects (per skill; config/skills.json "guards"). johnny-rl loads dataset (2026-12-22):
/// oneleg / getup / sit / scoot saturate servos on purpose (|load| >= 0.9 for 1-4 s), so they are alert-only after 5 s;
/// the hands push on the floor in sit / scoot / getup and the policies swing the arms, so the arm contact check is off.
enum class OverloadMode : std::uint8_t { Off, Alert, Ease };
struct GuardProfile {
  OverloadMode overload = OverloadMode::Ease;
  double overload_s = 0;    ///< 0 = ServoGuardParams::overload_s
  bool arm_contact = true;  ///< estimation/unexpected_contact checks the arms
};

struct ServoGuardParams {
  int limit_c = 62, shutdown_c = 67, hyst_c = 5;  ///< STS3215 default self-protection: 70 C
  int confirm_reads = 3;                          ///< consecutive slow-read samples over limit_c before acting
  double overload_frac = 0.9, overload_s = 1.0, clear_frac = 0.6;
  double backoff_rad = 0.05;
  double alert_cooldown_s = 10;  ///< per joint, on top of the clear_frac re-arm
};

class ServoGuard {
 public:
  struct Event {
    AlertType type = AlertType::Log;
    Severity sev = Severity::Info;
    int joint = -1;
    double value = 0;
  };
  static constexpr int kMaxEvents = 8;

  ServoGuardParams& params() { return p_; }
  void reset();
  /// Edits `work` (this tick's targets) and returns safety flags; appends events (see events()).
  std::uint32_t temperature(const JohnnyState& s, std::array<double, kNumJoints>& work);
  std::uint32_t overload(const JohnnyState& s, std::array<double, kNumJoints>& work, const GuardProfile& prof, double dt);
  int n_events() const { return n_ev_; }
  const Event& event(int i) const { return ev_[i]; }
  void clear_events() { n_ev_ = 0; }
  std::uint32_t limp_joints() const { return limp_; }
  std::uint32_t eased_joints() const { return eased_; }

 private:
  void push(AlertType t, Severity s, int j, double v);
  ServoGuardParams p_;
  std::array<bool, kNumJoints> hot_alerted_{}, ovl_alerted_{};
  std::array<std::uint32_t, kNumJoints> seen_seq_{};
  std::array<int, kNumJoints> over_n_{};
  std::array<double, kNumJoints> ovl_time_{}, ovl_cool_{};
  std::uint32_t limp_ = 0, eased_ = 0;
  std::array<Event, kMaxEvents> ev_{};
  int n_ev_ = 0;
};

}  // namespace johnny
