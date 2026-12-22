#pragma once
// StateEstimator: builds a JohnnyState every tick: observes and interprets, never changes the robot.
// (TelemetryManager transports JohnnyState, SkillManager acts on it.)
// Each tick it takes joint / IMU / battery / safety inputs, derives Posture, Motion and Health with hysteresis and
// debounce, publishes an immutable JohnnyState (seqlock), and raises edge-triggered alerts:
//   FellDown, StoodUp, Sitting, Walking, Stopped, ServoFault / ServoRecovered, ServoOverheat, ImuFault / ImuRecovered
#include <array>

#include "alerts/alert_bus.h"
#include "core/seqlock.h"
#include "robot/johnny_state.h"
#include "robot/joint.h"

namespace johnny {

struct PostureParams {
  // Tuned on johnny-rl's labelled sim data (10,367 samples, rl/exports/posture/posture.csv); see tests/test_posture.cpp.
  // Per label (p01..p99): Standing tilt 0-7.4 deg, Walking 4.9-17.7; squat mean knee 0.46-1.45, walking <= 0.34;
  // one-leg knee diff >= 0.98, walking <= 0.59; sitting hip pitch -1.74, squat >= -0.72; lying tilt 78-92 still;
  // falling tilt > 25 with |gyro| > 0.3; walking mean leg |dq| >= 0.29 (p01), standing <= 0.09 (p90).
  double upright_tilt_deg = 30.0;      ///< below: upright family (standing / walking / squat / one leg / sitting)
  double lying_tilt_deg = 55.0;        ///< above (and not falling): lying face up / down / side
  double falling_tilt_deg = 25.0;      ///< with falling_gyro: falling
  double falling_gyro_rad_s = 0.3;
  double squat_knee_rad = 0.40;        ///< mean knee bend (MJCF knee + = bend)
  double sit_hip_pitch_rad = -1.2;     ///< both hip pitches flexed beyond this (sim sitting: -1.74)
  double one_leg_knee_diff_rad = 0.8;  ///< |left knee - right knee| with one foot lifted
  double moving_dq_rad_s = 0.35;       ///< mean |dq| of the leg joints: on above, off below moving_off_fraction x
  double moving_off_fraction = 0.7;    ///< grid-searched on posture.csv: standing 98.0 %, walking 100 %
  double debounce_s = 0.2;             ///< candidate must persist this long (falling / fallen: immediate)
  Vec3 fwd_b{0, -1, 0};
  Vec3 gravity_nominal{0, 0, -1};
  int warn_temp_c = 60;
  double imu_max_age_s = 0.005;      ///< older IMU samples are not used for the estimate
};

class StateEstimator {
 public:
  StateEstimator(AlertBus* alerts, PostureParams p = {});

  struct Inputs {
    std::uint64_t tick = 0;
    Nanos t = 0, t_obs = 0, t_write = 0;
    const std::array<Joint*, kNumJoints>* joints = nullptr;
    ImuState imu;
    BatteryStatus battery;
    std::uint32_t safety_flags = 0;
    double tilt_deg = 0;
    std::string_view active_skill;
    float read_us = 0, compute_us = 0, write_us = 0, slow_us = 0, period_us = 0;
    std::uint32_t overruns = 0;
  };
  /// RT thread, once per tick: estimate_core + update_posture + publish. Returns the state.
  const JohnnyState& update(const Inputs& in, double dt);
  // the same, as separate pipeline stages
  void estimate_core(const Inputs& in);  ///< raw readings, joint/IMU health edges, motion, health (essential)
  void update_posture(double dt);        ///< posture classification + debounce + posture alerts (optional)
  void publish();                        ///< seqlock store of the snapshot (essential)
  JohnnyState& current() { return st_; }  ///< the snapshot being built this tick (RT thread only)
  /// Any thread: latest snapshot.
  JohnnyState latest() const { return out_.load(); }

  /// Pure classifier (no debounce), exposed for tests with labelled sim data.
  Posture classify(const JohnnyState& s) const;
  /// Motion hysteresis (also used by the tests on labelled sequences).
  static bool moving_step(double mean_leg_dq, bool was_moving, const PostureParams& p);
  const PostureParams& params() const { return p_; }

 private:
  void raise(AlertType t, Severity sev, std::string_view text, double v = 0, int joint = -1, int id = -1);
  AlertBus* alerts_;
  PostureParams p_;
  JohnnyState st_;
  Seqlock<JohnnyState> out_;
  Posture candidate_ = Posture::Unknown;
  double candidate_time_ = 0;
  EdgeTrigger moving_, imu_fault_;
  bool moving_now_ = false;
  std::array<EdgeTrigger, kNumJoints> joint_fault_{}, joint_hot_{};
  std::array<bool, kNumJoints> slow_err_alerted_{};
  Posture last_upright_ = Posture::Unknown;
};

}  // namespace johnny
