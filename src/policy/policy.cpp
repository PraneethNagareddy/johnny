#include "policy/policy.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <numbers>
#include <sstream>
#include <stdexcept>

namespace johnny::policy {
namespace {
constexpr double kPi = std::numbers::pi;
double clampd(double x, double lo, double hi) { return std::min(std::max(x, lo), hi); }
double wrap(double a) { return std::remainder(a, 2 * kPi); }

/// +amp -> -amp linearly over stance, -amp -> +amp by smoothstep over swing
double smooth_sweep(double p, double sf, double amp) {
  if (p < sf) return amp - 2 * amp * (p / sf);
  double s = (p - sf) / (1 - sf);
  return -amp + 2 * amp * (3 * s * s - 2 * s * s * s);
}
double fmod1(double x) {
  double r = std::fmod(x, 1.0);
  return r < 0 ? r + 1.0 : r;
}
}  // namespace

// ------------------------------------------------------------------ MLP
void Mlp::add_layer(Layer l) {
  if (!layers_.empty() && layers_.back().out != l.in) throw std::runtime_error("mlp: layer size mismatch");
  if (static_cast<int>(l.w.size()) != l.in * l.out || static_cast<int>(l.b.size()) != l.out)
    throw std::runtime_error("mlp: tensor size mismatch");
  std::size_t widest = std::max<std::size_t>(a_.size(), static_cast<std::size_t>(std::max(l.in, l.out)));
  a_.resize(widest);
  b_.resize(widest);
  layers_.push_back(std::move(l));
}

const float* Mlp::forward(const float* in) {
  const float* x = in;
  float* y = a_.data();
  for (std::size_t li = 0; li < layers_.size(); ++li) {
    const Layer& L = layers_[li];
    const bool hidden = li + 1 < layers_.size();
    for (int o = 0; o < L.out; ++o) {
      const float* w = L.w.data() + static_cast<std::size_t>(o) * L.in;
      float acc = 0.f;
      for (int i = 0; i < L.in; ++i) acc += w[i] * x[i];
      float v = acc + L.b[o];
      y[o] = hidden ? (v > 0.f ? v : std::expm1(v)) : v;
    }
    x = y;
    y = (y == a_.data()) ? b_.data() : a_.data();
  }
  return x;
}

// ------------------------------------------------------------------ reference gait (WalkEnv._ref_offsets)
double minjerk(double x) {
  x = clampd(x, 0.0, 1.0);
  return 10 * x * x * x - 15 * x * x * x * x + 6 * x * x * x * x * x;
}

JointVec ref_offsets(const RefGait& g, double phase, const Vec3& cmd, bool standing) {
  JointVec q{};
  q[g.arm_pitch[0]] = g.ref_arm_down;
  q[g.arm_pitch[1]] = -g.ref_arm_down;
  if (standing || (g.ref_roll == 0 && g.ref_lift == 0 && g.ref_stride == 0)) return q;
  const double sf = g.stance_frac, T = g.gait_period;
  const double A = clampd(g.ref_stride * cmd[0] * T / (2 * g.leg_len), -0.5, 0.5);
  const double sway = g.ref_roll * std::sin(2 * kPi * (phase - g.ref_sway_lead));
  double thigh[2] = {0, 0};
  for (int leg = 0; leg < 2; ++leg) {
    double p = fmod1(phase + (leg ? 0.5 : 0.0));
    double th, lift;
    if (p < sf) {
      th = -A + 2 * A * (p / sf);
      lift = 0.0;
    } else {
      double s = (p - sf) / (1 - sf);
      th = A - 2 * A * (3 * s * s - 2 * s * s * s);
      lift = std::sin(kPi * s);
    }
    thigh[leg] = th;
    double knee = g.ref_lift * lift;
    double hip = th - 0.5 * knee;
    q[g.hip_pitch[leg]] = hip;
    q[g.knee[leg]] = knee;
    q[g.ankle_pitch[leg]] = -(hip + knee);
    q[g.hip_roll_sway[leg]] = sway;
    q[g.ankle_roll[leg]] = -sway;
  }
  if (g.ref_turn != 0) {
    double Y = clampd(g.ref_turn * cmd[2] * sf * T / 2, -0.35, 0.35);
    for (int leg = 0; leg < 2; ++leg) q[g.yaw_turn[leg]] += smooth_sweep(fmod1(phase + (leg ? 0.5 : 0.0)), sf, Y);
  }
  if (g.ref_side != 0 && std::abs(cmd[1]) > 1e-3) {
    double L = clampd(g.ref_side * cmd[1] * T / 2 / 0.24, -0.25, 0.25);
    for (int leg = 0; leg < 2; ++leg) {
      double lv = smooth_sweep(fmod1(phase + (leg ? 0.5 : 0.0)), sf, L);
      q[g.abduction[leg]] += -lv;
      q[g.ankle_roll_side[leg]] += lv;
    }
  }
  q[g.arm_roll[0]] = g.ref_arm_swing * thigh[1];
  q[g.arm_roll[1]] = g.ref_arm_swing * thigh[0];
  return q;
}

JointVec squat_step(const RefGait& g, const SquatParams& P, SquatState& st, double dt) {
  st.move_t += dt;
  st.depth_ref = st.depth_from + (st.depth_cmd - st.depth_from) * minjerk(st.move_t / P.move_s);
  JointVec q = ref_offsets(g, 0.0, {0, 0, 0}, true);
  double k = P.knee_max * st.depth_ref;
  for (int leg = 0; leg < 2; ++leg) {
    q[g.knee[leg]] += k;
    q[g.hip_pitch[leg]] += -(1.0 - P.ankle_share) * k;
    q[g.ankle_pitch[leg]] += -P.ankle_share * k;
  }
  for (int r : g.arm_roll) q[r] += -P.arm_fwd * st.depth_ref;
  return q;
}

JointVec oneleg_step(const RefGait& g, const OneLegParams& P, OneLegState& st, double dt) {
  double p = st.p;
  const int cs = st.cmd_side;
  if (p == 0.0 && cs != 0) st.side = cs;
  double target = (cs != 0 && st.side == cs) ? 2.0 : 0.0;
  if (target > p)
    p = p < 1.0 ? std::min(1.0, p + dt / P.shift_s) : std::min(2.0, p + dt / P.lift_s);
  else if (target < p)
    p = p > 1.0 ? std::max(1.0, p - dt / P.lift_s) : std::max(0.0, p - dt / P.shift_s);
  st.p = p;
  JointVec q = ref_offsets(g, 0.0, {0, 0, 0}, true);
  double s_ = minjerk(std::min(p, 1.0)), l_ = minjerk(std::max(p - 1.0, 0.0));
  double gs = static_cast<double>(st.side);
  if (gs == 0) return q;
  for (int j : P.ankle_roll_idx) q[j] += -gs * P.lean * s_;
  for (int j : P.abduction_idx) q[j] += gs * P.lean * s_;
  int free = gs > 0 ? 1 : 0;
  if (P.free_abd) {
    q[P.abduction_idx[free]] += -gs * P.lean * s_ * l_ - gs * (-*P.free_abd) * l_;
    q[P.ankle_roll_idx[free]] += gs * P.lean * s_ * l_ + gs * (-*P.free_abd) * l_;
  }
  double k = P.lift_knee * l_;
  q[g.knee[free]] += k;
  q[g.hip_pitch[free]] += -k / 2;
  q[g.ankle_pitch[free]] += -k / 2;
  return q;
}

// ------------------------------------------------------------------ loading
namespace {
using nlohmann::json;
JointVec jvec(const json& j, const char* key) {
  JointVec v{};
  const json& a = j.at(key);
  if (a.size() != kNumJoints) throw std::runtime_error(std::string("policy.json: ") + key + " must have 18 entries");
  for (int i = 0; i < kNumJoints; ++i) v[i] = a[i].get<double>();
  return v;
}
JointVec jvec_of(const json& a) {
  JointVec v{};
  if (a.size() != kNumJoints) throw std::runtime_error("policy.json: joint vector of wrong size");
  for (int i = 0; i < kNumJoints; ++i) v[i] = a[i].get<double>();
  return v;
}
std::array<int, 2> pair(const json& j, const char* key) { return {j.at(key)[0].get<int>(), j.at(key)[1].get<int>()}; }
ObsBlock::Kind block_kind(const std::string& n) {
  using K = ObsBlock::Kind;
  if (n == "gravity_base") return K::GravityBase;
  if (n == "gyro") return K::Gyro;
  if (n == "command") return K::Command;
  if (n == "joint_pos") return K::JointPos;
  if (n == "joint_vel") return K::JointVel;
  if (n == "prev_action") return K::PrevAction;
  if (n == "clock") return K::Clock;
  if (n == "heading_err") return K::HeadingErr;
  if (n == "skill") return K::Skill;
  if (n == "ref") return K::Ref;
  if (n == "progress") return K::Progress;
  if (n == "face_up") return K::FaceUp;
  throw std::runtime_error("policy.json: unknown obs block '" + n + "'");
}
}  // namespace

PolicyExport PolicyExport::load(const std::string& dir) {
  std::ifstream f(dir + "/policy.json");
  if (!f) throw std::runtime_error("cannot open " + dir + "/policy.json");
  json j = json::parse(f);
  if (j.value("format", "") != "johnny-policy/1") throw std::runtime_error("unsupported policy format in " + dir);
  PolicyExport ex;
  ex.dir = dir;
  ex.run = j.value("run", "");
  std::string skill = j.value("skill", "walk");
  ex.skill = skill == "squat"    ? SkillKind::Squat
             : skill == "oneleg" ? SkillKind::OneLeg
             : skill == "getup"  ? SkillKind::GetUp
                                 : SkillKind::Walk;
  ex.dt = j.at("control_dt");
  const auto& names = j.at("joint_names");
  for (int i = 0; i < kNumJoints; ++i)
    if (names.at(i).get<std::string>() != kMjcfJointNames[i])
      throw std::runtime_error("policy.json: joint order differs from MJCF at index " + std::to_string(i));
  ex.q_default = jvec(j, "q_default");
  ex.ctrl_lo = jvec(j, "ctrl_lo");
  ex.ctrl_hi = jvec(j, "ctrl_hi");
  ex.action_scale = jvec(j, "action_scale");
  ex.obs_dim = j.at("obs_dim");
  int covered = 0;
  for (auto& b : j.at("obs_layout")) {
    ObsBlock ob{block_kind(b.at("name")), b.at("start"), b.at("size")};
    if (ob.start != covered) throw std::runtime_error("policy.json: obs_layout has a gap");
    covered += ob.size;
    ex.layout.push_back(ob);
  }
  if (covered != ex.obs_dim) throw std::runtime_error("policy.json: obs_layout does not cover obs_dim");
  const auto& on = j.at("obs_norm");
  double eps = on.at("eps");
  ex.obs_clip = on.at("clip");
  for (int i = 0; i < ex.obs_dim; ++i) {
    ex.obs_mean.push_back(on.at("mean").at(i));
    ex.obs_inv_std.push_back(1.0 / std::sqrt(on.at("var").at(i).get<double>() + eps));
  }
  const auto& c = j.at("controller");
  ex.action_filter = c.at("action_filter");
  ex.max_ctrl_speed = c.at("max_ctrl_speed");
  if (j.contains("ref_gait")) {
  const auto& g = j.at("ref_gait");
  RefGait& r = ex.ref;
  r.gait_period = g.at("gait_period");
  r.stance_frac = g.at("stance_frac");
  r.leg_len = g.at("leg_len");
  r.ref_roll = g.at("ref_roll");
  r.ref_lift = g.at("ref_lift");
  r.ref_stride = g.at("ref_stride");
  r.ref_sway_lead = g.at("ref_sway_lead");
  r.ref_arm_down = g.at("ref_arm_down");
  r.ref_arm_swing = g.at("ref_arm_swing");
  r.ref_turn = g.at("ref_turn");
  r.ref_side = g.at("ref_side");
  const auto& ji = g.at("joint_idx");
  r.hip_pitch = pair(ji, "hip_pitch");
  r.knee = pair(ji, "knee");
  r.ankle_pitch = pair(ji, "ankle_pitch");
  r.hip_roll_sway = pair(ji, "hip_roll_sway");
  r.ankle_roll = pair(ji, "ankle_roll");
  r.yaw_turn = pair(ji, "yaw_turn");
  r.abduction = pair(ji, "abduction");
  r.ankle_roll_side = pair(ji, "ankle_roll_side");
  r.arm_pitch = pair(ji, "arm_pitch");
  r.arm_roll = pair(ji, "arm_roll");
  }
  if (j.contains("skill_params")) {
    const auto& p = j["skill_params"];
    if (ex.skill == SkillKind::Squat) {
      ex.squat = {p.at("knee_max"), p.at("ankle_share"), p.at("arm_fwd"), p.at("move_s")};
    } else if (ex.skill == SkillKind::GetUp) {
      GetUpParams& gp = ex.getup;
      for (auto& k : p.at("rollover_keys")) gp.rollover_keys.push_back(jvec_of(k));
      for (auto& k : p.at("prone_keys")) gp.prone_keys.push_back(jvec_of(k));
      for (auto& d : p.at("rollover_durs")) gp.rollover_durs.push_back(d.get<double>());
      for (auto& d : p.at("prone_durs")) gp.prone_durs.push_back(d.get<double>());
      if (gp.rollover_keys.size() != gp.rollover_durs.size() || gp.prone_keys.size() != gp.prone_durs.size() ||
          gp.prone_keys.empty())
        throw std::runtime_error("policy.json: getup keys / durations mismatch");
      gp.retries = p.value("retries", 2);
      gp.retry_after_s = p.value("retry_after_s", 1.0);
      gp.retry_com_h_frac = p.value("retry_com_h_frac", 0.6);
      gp.hold_s = p.value("hold_s", 3.0);
      for (int k = 0; k < 3; ++k) gp.axis_f[k] = p.at("axis_f_base").at(k);
    } else if (ex.skill == SkillKind::OneLeg) {
      ex.oneleg.lean = p.at("lean");
      ex.oneleg.lift_knee = p.at("lift_knee");
      ex.oneleg.shift_s = p.at("shift_s");
      ex.oneleg.lift_s = p.at("lift_s");
      if (p.at("free_abd").is_null()) ex.oneleg.free_abd.reset(); else ex.oneleg.free_abd = p.at("free_abd").get<double>();
      ex.oneleg.ankle_roll_idx = pair(p, "ankle_roll_idx");
      ex.oneleg.abduction_idx = pair(p, "abduction_idx");
    }
  }
  if (j.contains("frames")) {
    const auto& fr = j["frames"];
    for (int k = 0; k < 3; ++k) {
      ex.fwd_b[k] = fr.at("fwd_b").at(k);
      ex.gravity_nominal[k] = fr.at("gravity_obs_nominal").at(k);
    }
  }

  // weights
  std::ifstream wf(dir + "/weights.bin", std::ios::binary);
  if (!wf) throw std::runtime_error("cannot open " + dir + "/weights.bin");
  std::vector<float> w;
  wf.seekg(0, std::ios::end);
  std::size_t bytes = static_cast<std::size_t>(wf.tellg());
  wf.seekg(0);
  w.resize(bytes / 4);
  wf.read(reinterpret_cast<char*>(w.data()), static_cast<std::streamsize>(bytes));
  static_assert(sizeof(float) == 4);
  // weights.bin is float32 little-endian; every supported host (aarch64, x86-64, Apple) is little-endian
  auto tensor = [&](const std::string& name, std::size_t expect) {
    for (auto& e : j.at("weights"))
      if (e.at("name") == name) {
        std::size_t off = e.at("offset_floats"), n = e.at("count");
        if (n != expect || off + n > w.size()) throw std::runtime_error("weights: bad tensor " + name);
        return std::vector<float>(w.begin() + static_cast<long>(off), w.begin() + static_cast<long>(off + n));
      }
    throw std::runtime_error("weights: missing tensor " + name);
  };
  const auto& layers = j.at("actor").at("layers");
  for (std::size_t i = 0; i < layers.size(); ++i) {
    Mlp::Layer L;
    L.in = layers[i][0];
    L.out = layers[i][1];
    L.w = tensor("l" + std::to_string(i) + ".weight", static_cast<std::size_t>(L.in) * L.out);
    L.b = tensor("l" + std::to_string(i) + ".bias", static_cast<std::size_t>(L.out));
    ex.mlp.add_layer(std::move(L));
  }
  if (ex.mlp.in_dim() != ex.obs_dim || ex.mlp.out_dim() != kNumJoints)
    throw std::runtime_error("policy: actor dims do not match obs_dim / 18 actions");
  return ex;
}

// ------------------------------------------------------------------ get-up reference
JointVec getup_ref(const GetUpParams& p, const GetUpState& s, double t) {
  // segments: q0 -> rollover... -> prone..., each min-jerk over its duration
  const JointVec* prev = &s.q0;
  double t0 = 0;
  auto seg = [&](const std::vector<JointVec>& keys, const std::vector<double>& durs, JointVec& out) -> bool {
    for (std::size_t i = 0; i < keys.size(); ++i) {
      double t1 = t0 + durs[i];
      if (t < t1) {
        double x = minjerk((t - t0) / (t1 - t0));
        for (int j = 0; j < kNumJoints; ++j) out[j] = (*prev)[j] + (keys[i][j] - (*prev)[j]) * x;
        return true;
      }
      prev = &keys[i];
      t0 = t1;
    }
    return false;
  };
  JointVec out{};
  if (s.face_up && seg(p.rollover_keys, p.rollover_durs, out)) return out;
  if (seg(p.prone_keys, p.prone_durs, out)) return out;
  return p.prone_keys.back();
}

void getup_begin(const GetUpParams& p, GetUpState& s, const JointVec& q0, const Vec3& g) {
  const double d = g[0] * p.axis_f[0] + g[1] * p.axis_f[1] + g[2] * p.axis_f[2];
  s.face_up = !(d > p.face_down_dot);
  s.q0 = q0;
  s.t = 0;
  s.T_script = 0;
  if (s.face_up)
    for (double x : p.rollover_durs) s.T_script += x;
  for (double x : p.prone_durs) s.T_script += x;
}

// ------------------------------------------------------------------ runtime
PolicyRuntime::PolicyRuntime(const PolicyExport& ex) : ex_(ex), mlp_(ex.mlp) {
  tr_.obs_raw.resize(ex.obs_dim);
  tr_.obs_norm.resize(ex.obs_dim);
  in_f_.resize(ex.obs_dim);
  reset(0.0);
}

void PolicyRuntime::reset(double yaw) {
  a_f_.fill(0);
  prev_a_.fill(0);
  q_prev_ = ex_.q_default;
  phase_ = 0;
  ref_yaw_ = yaw;
  squat_ = {};
  oneleg_ = {};
  getup_ = {};
}

void PolicyRuntime::begin_getup(const JointVec& q0, const Vec3& gravity_b) {
  int tries = getup_.tries;
  getup_begin(ex_.getup, getup_, q0, gravity_b);
  getup_.tries = tries;
}

void PolicyRuntime::set_command(const Vec3& cmd) {
  if (ex_.skill == SkillKind::Squat) {
    squat_.command(cmd[0]);
  } else if (ex_.skill == SkillKind::OneLeg) {
    oneleg_.cmd_side = cmd[0] > 0.5 ? 1 : cmd[0] < -0.5 ? -1 : 0;
  } else {
    cmd_ = cmd;
  }
}

bool PolicyRuntime::standing() const {
  if (ex_.skill != SkillKind::Walk) return true;
  return std::abs(cmd_[0]) < ex_.stand_vx && std::abs(cmd_[1]) < ex_.stand_vy && std::abs(cmd_[2]) < ex_.stand_yaw;
}

void PolicyRuntime::set_state(const JointVec& a_f, const JointVec& q_target_prev, const JointVec& prev_action,
                              double phase) {
  a_f_ = a_f;
  q_prev_ = q_target_prev;
  prev_a_ = prev_action;
  phase_ = phase;
}

void PolicyRuntime::build_obs(const PolicyInputs& in, std::vector<double>& obs) const {
  obs.resize(ex_.obs_dim);
  const bool st = standing();
  for (const ObsBlock& b : ex_.layout) {
    double* o = obs.data() + b.start;
    switch (b.kind) {
      case ObsBlock::Kind::GravityBase:
        for (int k = 0; k < 3; ++k) o[k] = in.gravity_b[k];
        break;
      case ObsBlock::Kind::Gyro:
        for (int k = 0; k < 3; ++k) o[k] = 0.25 * in.gyro_b[k];
        break;
      case ObsBlock::Kind::Command:
        o[0] = 4 * cmd_[0];
        o[1] = 4 * cmd_[1];
        o[2] = cmd_[2];
        break;
      case ObsBlock::Kind::JointPos:
        for (int j = 0; j < kNumJoints; ++j) o[j] = in.q[j] - ex_.q_default[j];
        break;
      case ObsBlock::Kind::JointVel:
        for (int j = 0; j < kNumJoints; ++j) o[j] = 0.05 * in.dq[j];
        break;
      case ObsBlock::Kind::PrevAction:
        for (int j = 0; j < kNumJoints; ++j) o[j] = prev_a_[j];
        break;
      case ObsBlock::Kind::Clock:
        o[0] = st ? 0.0 : std::sin(2 * kPi * phase_);
        o[1] = st ? 0.0 : std::cos(2 * kPi * phase_);
        break;
      case ObsBlock::Kind::HeadingErr:
        o[0] = clampd(wrap(in.yaw - ref_yaw_), -1.0, 1.0);
        break;
      case ObsBlock::Kind::Skill:
        if (ex_.skill == SkillKind::Squat) {
          const SquatState& s = squat_;
          double moving = s.move_t < ex_.squat.move_s ? 1.0 : 0.0;
          double sg = (s.depth_cmd > s.depth_from) - (s.depth_cmd < s.depth_from);
          o[0] = s.depth_cmd;
          o[1] = s.depth_ref;
          o[2] = moving * sg;
          o[3] = std::min(1.0, s.move_t / ex_.squat.move_s);
        } else if (ex_.skill == SkillKind::OneLeg) {
          const OneLegState& s = oneleg_;
          o[0] = s.cmd_side;
          o[1] = s.side;
          o[2] = minjerk(std::min(s.p, 1.0));
          o[3] = minjerk(std::max(s.p - 1.0, 0.0));
        } else {
          for (int k = 0; k < b.size; ++k) o[k] = 0;
        }
        break;
      case ObsBlock::Kind::Ref: {
        JointVec r = getup_ref(ex_.getup, getup_, getup_.t);
        for (int j = 0; j < kNumJoints; ++j) o[j] = r[j] - ex_.q_default[j];
        break;
      }
      case ObsBlock::Kind::Progress:
        o[0] = getup_.T_script > 0 ? std::min(1.0, getup_.t / getup_.T_script) : 1.0;
        break;
      case ObsBlock::Kind::FaceUp: o[0] = getup_.face_up ? 1.0 : 0.0; break;
    }
  }
}

void PolicyRuntime::normalize(const std::vector<double>& obs, std::vector<double>& out) const {
  out.resize(ex_.obs_dim);
  for (int i = 0; i < ex_.obs_dim; ++i)
    out[i] = clampd((obs[i] - ex_.obs_mean[i]) * ex_.obs_inv_std[i], -ex_.obs_clip, ex_.obs_clip);
}

void PolicyRuntime::infer(const std::vector<double>& obs_norm, JointVec& mean) {
  for (int i = 0; i < ex_.obs_dim; ++i) in_f_[i] = static_cast<float>(obs_norm[i]);
  const float* y = mlp_.forward(in_f_.data());
  for (int j = 0; j < kNumJoints; ++j) mean[j] = y[j];
}

const JointVec& PolicyRuntime::step(const PolicyInputs& in) {
  const double dt = ex_.dt;
  build_obs(in, tr_.obs_raw);
  normalize(tr_.obs_raw, tr_.obs_norm);
  infer(tr_.obs_norm, tr_.action_mean);
  const bool st = standing();
  for (int j = 0; j < kNumJoints; ++j) {
    tr_.a[j] = clampd(tr_.action_mean[j], -1.0, 1.0);
    a_f_[j] = ex_.action_filter * tr_.a[j] + (1 - ex_.action_filter) * a_f_[j];
    tr_.a_f[j] = a_f_[j];
  }
  switch (ex_.skill) {
    case SkillKind::Walk: tr_.ref = ref_offsets(ex_.ref, phase_, cmd_, st); break;
    case SkillKind::Squat: tr_.ref = squat_step(ex_.ref, ex_.squat, squat_, dt); break;
    case SkillKind::OneLeg: tr_.ref = oneleg_step(ex_.ref, ex_.oneleg, oneleg_, dt); break;
    case SkillKind::GetUp: {
      JointVec r = getup_ref(ex_.getup, getup_, getup_.t + dt);
      for (int j = 0; j < kNumJoints; ++j) tr_.ref[j] = r[j] - ex_.q_default[j];
      break;
    }
  }
  const double md = ex_.max_ctrl_speed * dt;
  for (int j = 0; j < kNumJoints; ++j) {
    double desired = ex_.q_default[j] + tr_.ref[j] + ex_.action_scale[j] * a_f_[j];
    double t = clampd(desired, q_prev_[j] - md, q_prev_[j] + md);
    tr_.q_target[j] = clampd(t, ex_.ctrl_lo[j], ex_.ctrl_hi[j]);
  }
  tr_.phase = phase_;
  tr_.standing = st;
  // post-step updates (the next obs sees these)
  phase_ = st ? 0.0 : fmod1(phase_ + dt / ex_.ref.gait_period);
  ref_yaw_ = wrap(ref_yaw_ + cmd_[2] * dt);
  prev_a_ = tr_.a;
  q_prev_ = tr_.q_target;
  if (ex_.skill == SkillKind::GetUp) getup_.t += dt;
  return tr_.q_target;
}

}  // namespace johnny::policy
