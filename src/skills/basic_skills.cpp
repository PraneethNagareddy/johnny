#include "skills/basic_skills.h"

#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>

#include "policy/policy.h"
#include "robot/robot.h"

namespace johnny {
namespace {
JointMask online_mask(const JohnnyState& s, ResourceSet r) {
  JointMask m = joints_of(r);
  for (int j = 0; j < kNumJoints; ++j) m[j] = m[j] && s.online[j];
  return m;
}
}  // namespace

void HoldSkill::enter(SkillContext& ctx, const JohnnyState& s) {
  q_ = s.q;
  mask_ = online_mask(s, res_);
  if (ctx.robot) ctx.robot->jointBus().setTorque(true, mask_);
}

void HoldSkill::step(const JohnnyState&, JointTargets& desired, JointMask& drive) {
  for (int j = 0; j < kNumJoints; ++j)
    if (mask_[j]) desired[j] = q_[j], drive[j] = true;
}

void RelaxSkill::enter(SkillContext& ctx, const JohnnyState&) {
  if (ctx.robot) ctx.robot->jointBus().setTorque(false, joints_of(resources()));
}

// ---- KeyframeSkill
KeyframeSkill::KeyframeSkill(Spec spec) : spec_(std::move(spec)) {
  if (spec_.frames.empty()) throw std::runtime_error("keyframe skill '" + spec_.name + "': no keyframes");
  for (auto& f : spec_.frames)
    for (int j = 0; j < kNumJoints; ++j) mask_[j] = mask_[j] || f.set[j];
  for (std::size_t i = 1; i < spec_.frames.size(); ++i)
    if (spec_.frames[i].t <= spec_.frames[i - 1].t)
      throw std::runtime_error("keyframe skill '" + spec_.name + "': times must increase");
  if (spec_.frames.front().t <= 0) throw std::runtime_error("keyframe skill '" + spec_.name + "': first t must be > 0");
  res_ = resources_of(mask_);
  full_.resize(spec_.frames.size());
}

Preconditions KeyframeSkill::preconditions() const {
  Preconditions p;
  p.postures = spec_.postures;
  p.fall_detection = spec_.fall_detection;
  p.battery_not_critical = spec_.battery_not_critical;
  p.no_fault_in_resources = true;
  return p;
}

void KeyframeSkill::request_exit() {
  const auto& F = spec_.frames;
  const int c = spec_.cycle_frames;
  if (c <= 0) {
    exit_at_ = t_;  // not cyclic: exit now
    return;
  }
  // frames = lead-in (n % c) + k cycles: boundaries after the lead-in and after each cycle
  const int n = static_cast<int>(F.size()), lead = n % c;
  for (int b = lead - 1 + c; b < n; b += c)
    if (b >= 0 && F[b].t >= t_) {
      exit_at_ = F[b].t;
      return;
    }
  exit_at_ = F.back().t;
}

void KeyframeSkill::enter(SkillContext& ctx, const JohnnyState& s) {
  dt_ = ctx.dt;
  t_ = 0;
  exit_at_ = -1;
  // from the current target where torque is on (no jump), else the measured pose
  for (int j = 0; j < kNumJoints; ++j) start_[j] = s.torque[j] ? s.target[j] : s.q[j];
  JointTargets cur = start_;  // unlisted joints carry the value forward
  for (std::size_t i = 0; i < spec_.frames.size(); ++i) {
    for (int j = 0; j < kNumJoints; ++j)
      if (spec_.frames[i].set[j]) cur[j] = spec_.frames[i].q[j];
    full_[i] = cur;
  }
  JointMask m{};
  for (int j = 0; j < kNumJoints; ++j) m[j] = mask_[j] && s.online[j];
  if (ctx.robot) ctx.robot->jointBus().setTorque(true, m);
}

void KeyframeSkill::step(const JohnnyState&, JointTargets& desired, JointMask& drive) {
  t_ += dt_;
  const auto& F = spec_.frames;
  std::size_t i = 0;
  while (i < F.size() && F[i].t < t_) ++i;
  JointTargets q;
  if (i >= F.size()) {
    q = full_.back();
  } else {
    const JointTargets& a = i == 0 ? start_ : full_[i - 1];
    double t0 = i == 0 ? 0.0 : F[i - 1].t;
    double x = policy::minjerk((t_ - t0) / (F[i].t - t0));
    for (int j = 0; j < kNumJoints; ++j) q[j] = a[j] + (full_[i][j] - a[j]) * x;
  }
  for (int j = 0; j < kNumJoints; ++j)
    if (mask_[j]) desired[j] = q[j], drive[j] = true;
}

std::unique_ptr<KeyframeSkill> KeyframeSkill::from_json(const std::string& text) {
  nlohmann::json j = nlohmann::json::parse(text);
  Spec s;
  s.name = j.at("name").get<std::string>();
  if (j.contains("postures")) {
    s.postures = 0;
    for (auto& p : j["postures"]) {
      auto ps = parse_posture(p.get<std::string>());
      if (!ps) throw std::runtime_error("keyframe skill '" + s.name + "': unknown posture " + p.get<std::string>());
      s.postures |= posture_bit(*ps);
    }
  }
  if (j.contains("result_posture")) {
    s.result = parse_posture(j["result_posture"].get<std::string>());
    if (!s.result) throw std::runtime_error("keyframe skill '" + s.name + "': unknown result_posture");
  }
  s.fall_detection = j.value("fall_detection", true);
  s.cycle_frames = j.value("cycle_frames", 0);
  s.battery_not_critical = j.value("battery_not_critical", false);
  std::string intr = j.value("interruptible", std::string("anytime"));
  s.interruptible = intr == "never" ? Interruptible::Never
                    : intr == "safe_moment" ? Interruptible::SafeMoment
                                            : Interruptible::Anytime;
  for (auto& k : j.at("keyframes")) {
    Frame f;
    f.t = k.at("t");
    for (auto& [name, v] : k.at("q").items()) {
      int idx = mjcf_index(name);
      if (idx < 0) throw std::runtime_error("keyframe skill '" + s.name + "': unknown joint " + name);
      f.q[idx] = v.get<double>();
      f.set[idx] = true;
    }
    s.frames.push_back(f);
  }
  return std::make_unique<KeyframeSkill>(std::move(s));
}

std::unique_ptr<KeyframeSkill> KeyframeSkill::load_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return from_json(ss.str());
}

// ---- SafeSit
void SafeSitSkill::enter(SkillContext& ctx, const JohnnyState& s) {
  dt_ = ctx.dt;
  t_ = 0;
  // from the current TARGET where torque is on (johnny-rl: from the measured pose with the arms elsewhere it fell)
  for (int j = 0; j < kNumJoints; ++j) start_[j] = s.torque[j] ? s.target[j] : s.q[j];
  mask_ = online_mask(s, kAllLimbs);
  if (ctx.robot) ctx.robot->jointBus().setTorque(true, mask_);
}

void SafeSitSkill::step(const JohnnyState&, JointTargets& desired, JointMask& drive) {
  t_ += dt_;
  double x = policy::minjerk(std::min(1.0, t_ / dur_));
  for (int j = 0; j < kNumJoints; ++j)
    if (mask_[j]) desired[j] = start_[j] + (pose_[j] - start_[j]) * x, drive[j] = true;
}

}  // namespace johnny
