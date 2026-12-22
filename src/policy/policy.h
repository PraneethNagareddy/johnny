#pragma once
// Policy runtime: loads a johnny-policy/1 export (policy.json + weights.bin from johnny-rl/rl/export_policy.py) and
// runs the deploy pipeline exactly as rl/verify_export.py does:
//   obs (layout from policy.json) -> normalize -> MLP (ELU) -> a = clip(mean, ±1) -> a_f = f*a + (1-f)*a_f
//   desired = q_default + ref_offsets + action_scale * a_f -> rate limit vs previous target -> clip(ctrl_lo, ctrl_hi)
//   then phase / ref_yaw / skill-state updates, prev_action = a
// No allocation per step: all buffers are sized at load time.
#include <array>
#include <optional>
#include <string>
#include <vector>

#include "joints/joint_map.h"
#include "sensors/vec.h"

namespace johnny::policy {

using JointVec = std::array<double, kNumJoints>;

/// Dense MLP, float32 weights row-major [out, in], ELU(alpha = 1) on hidden layers, linear output.
class Mlp {
 public:
  struct Layer {
    int in = 0, out = 0;
    std::vector<float> w, b;
  };
  void add_layer(Layer l);
  /// in: layers.front().in floats; returns a pointer to layers.back().out floats (valid until the next call).
  const float* forward(const float* in);
  int in_dim() const { return layers_.empty() ? 0 : layers_.front().in; }
  int out_dim() const { return layers_.empty() ? 0 : layers_.back().out; }
  const std::vector<Layer>& layers() const { return layers_; }

 private:
  std::vector<Layer> layers_;
  std::vector<float> a_, b_;
};

struct RefGait {
  double gait_period = 0.8, stance_frac = 0.6, leg_len = 0.137;
  double ref_roll = 0, ref_lift = 0, ref_stride = 0, ref_sway_lead = 0;
  double ref_arm_down = 1.4, ref_arm_swing = 0, ref_turn = 0, ref_side = 0;
  // [left, right] MJCF indices (arm_pitch / arm_roll as given in the export)
  std::array<int, 2> hip_pitch{}, knee{}, ankle_pitch{}, hip_roll_sway{}, ankle_roll{}, yaw_turn{}, abduction{},
      ankle_roll_side{}, arm_pitch{}, arm_roll{};
};
/// WalkEnv._ref_offsets: reference gait joint offsets (MJCF rad) for phase in [0,1) and cmd (vx, vy, yaw).
JointVec ref_offsets(const RefGait& g, double phase, const Vec3& cmd, bool standing);
double minjerk(double x);

struct SquatParams {
  double knee_max = 1.45, ankle_share = 0.5, arm_fwd = 1.0, move_s = 1.6;
};
struct SquatState {
  double depth_cmd = 0, depth_ref = 0, depth_from = 0, move_t = 0;
  /// New depth command (applied between steps).
  void command(double depth) {
    if (depth == depth_cmd) return;
    depth_from = depth_ref;
    depth_cmd = depth;
    move_t = 0;
  }
};
JointVec squat_step(const RefGait& g, const SquatParams& p, SquatState& s, double dt);

struct OneLegParams {
  double lean = 0.25, lift_knee = 1.3, shift_s = 1.2, lift_s = 0.8;
  std::optional<double> free_abd = 0.1;
  std::array<int, 2> ankle_roll_idx{11, 17}, abduction_idx{6, 12};
};
struct OneLegState {
  int cmd_side = 0;  ///< +1 stand on LEFT leg (right lifts), -1 stand on RIGHT, 0 both feet
  int side = 0;
  double p = 0;      ///< 0 -> 1 weight shift, 1 -> 2 lift
};
JointVec oneleg_step(const RefGait& g, const OneLegParams& p, OneLegState& s, double dt);

/// Get-up (getup3_e1): keyframe reference + residual policy (johnny-rl rl/export_getup.py, getup_ref() in
/// rl/verify_export.py). keys = [q0 = joint pose at attempt start] + (rollover_keys if face up) + prone_keys,
/// min-jerk between keys, the last key held after T_script. target = q_ref(t + dt) + action_scale * a_f.
struct GetUpParams {
  std::vector<JointVec> rollover_keys, prone_keys;
  std::vector<double> rollover_durs, prone_durs;
  int retries = 2;
  double retry_after_s = 1.0, retry_com_h_frac = 0.6, hold_s = 3.0;
  Vec3 axis_f{0, -1, 0};     ///< chest-forward axis in base_link
  double face_down_dot = 0.5;  ///< face down if gravity_b . axis_f > this (= -(R axis_f)_z)
};
struct GetUpState {
  double t = 0;  ///< s since the attempt started
  bool face_up = false;
  int tries = 0;
  double T_script = 0;
  JointVec q0{};
};
/// Absolute joint reference (MJCF rad) of the current attempt at time t. No allocation.
JointVec getup_ref(const GetUpParams& p, const GetUpState& s, double t);
/// Start an attempt from pose q0: face up / down from gravity, T_script from the durations.
void getup_begin(const GetUpParams& p, GetUpState& s, const JointVec& q0, const Vec3& gravity_b);

enum class SkillKind { Walk, Squat, OneLeg, GetUp };

struct ObsBlock {
  enum class Kind { GravityBase, Gyro, Command, JointPos, JointVel, PrevAction, Clock, HeadingErr, Skill,
                    Ref, Progress, FaceUp };  // the last three: get-up
  Kind kind;
  int start = 0, size = 0;
};

/// Everything in one export directory.
struct PolicyExport {
  std::string dir, run;
  SkillKind skill = SkillKind::Walk;
  double dt = 0.02;
  int obs_dim = 0;
  JointVec q_default{}, ctrl_lo{}, ctrl_hi{}, action_scale{};
  std::vector<double> obs_mean, obs_inv_std;
  double obs_clip = 10;
  std::vector<ObsBlock> layout;
  double action_filter = 0.6, max_ctrl_speed = 4.0;
  double stand_vx = 0.03, stand_vy = 0.03, stand_yaw = 0.1;
  RefGait ref;
  SquatParams squat;
  OneLegParams oneleg;
  GetUpParams getup;
  Vec3 fwd_b{0, -1, 0}, gravity_nominal{0, 0, -1};
  Mlp mlp;

  static PolicyExport load(const std::string& dir);
};

/// Sensor inputs for one step, MJCF / base_link conventions.
struct PolicyInputs {
  Vec3 gravity_b{0, 0, -1};
  Vec3 gyro_b{0, 0, 0};
  double yaw = 0;
  JointVec q{}, dq{};
};

/// Per-step intermediate values (for tests and logging).
struct PolicyTrace {
  std::vector<double> obs_raw, obs_norm;
  JointVec action_mean{}, a{}, a_f{}, ref{}, q_target{};
  double phase = 0;
  bool standing = true;
};

class PolicyRuntime {
 public:
  explicit PolicyRuntime(const PolicyExport& ex);

  /// Episode start: a_f = 0, prev_action = 0, q_target_prev = q_default, phase = 0, ref_yaw = yaw, skill state reset.
  void reset(double yaw);
  /// Walk / run: velocity command (m/s, m/s, rad/s). Squat: depth in cmd[0]. OneLeg: side in cmd[0] (-1, 0, +1).
  void set_command(const Vec3& cmd);
  /// One 50 Hz step. Returns q_target (MJCF rad).
  const JointVec& step(const PolicyInputs& in);

  // stage functions (exposed for the golden tests)
  void build_obs(const PolicyInputs& in, std::vector<double>& obs) const;
  void normalize(const std::vector<double>& obs, std::vector<double>& out) const;
  void infer(const std::vector<double>& obs_norm, JointVec& mean);

  bool standing() const;
  const PolicyExport& exported() const { return ex_; }
  const PolicyTrace& trace() const { return tr_; }
  double phase() const { return phase_; }
  double ref_yaw() const { return ref_yaw_; }
  const SquatState& squat_state() const { return squat_; }
  const OneLegState& oneleg_state() const { return oneleg_; }
  const GetUpState& getup_state() const { return getup_; }
  /// Get-up: start an attempt from the measured pose (also used for retries; increments tries).
  void begin_getup(const JointVec& q0, const Vec3& gravity_b);
  // state injection for golden replay
  void set_state(const JointVec& a_f, const JointVec& q_target_prev, const JointVec& prev_action, double phase);
  void set_squat_state(const SquatState& s) { squat_ = s; }
  void set_oneleg_state(const OneLegState& s) { oneleg_ = s; }
  void set_getup_state(const GetUpState& s) { getup_ = s; }

 private:
  const PolicyExport& ex_;
  Mlp mlp_;  // own copy: forward() uses internal scratch buffers
  JointVec a_f_{}, prev_a_{}, q_prev_{};
  double phase_ = 0, ref_yaw_ = 0;
  Vec3 cmd_{0, 0, 0};
  SquatState squat_;
  OneLegState oneleg_;
  GetUpState getup_;
  PolicyTrace tr_;
  std::vector<float> in_f_;
};

}  // namespace johnny::policy
