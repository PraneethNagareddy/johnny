#pragma once
// Basic skills: Hold, Relax, SafeSit, EStop; and KeyframeSkill (gestures, sit, stand-from-sit, scripted get-up).
#include <memory>
#include <string>
#include <vector>

#include "skills/skill.h"

namespace johnny {

/// Torque on, hold the pose measured at entry. Resources are set by whoever starts it (default all limbs).
class HoldSkill final : public Skill {
 public:
  explicit HoldSkill(ResourceSet r = kAllLimbs) : res_(r) {}
  std::string_view name() const override { return "hold"; }
  ResourceSet resources() const override { return res_; }
  void claim(ResourceSet r) { res_ = r; }
  void enter(SkillContext& ctx, const JohnnyState& s) override;
  void step(const JohnnyState& s, JointTargets& desired, JointMask& drive) override;

 private:
  ResourceSet res_;
  JointTargets q_{};
  JointMask mask_{};
};

/// Torque off (limp) on the resources. Used after a fall.
class RelaxSkill final : public Skill {
 public:
  std::string_view name() const override { return "relax"; }
  ResourceSet resources() const override { return kAllLimbs; }
  Preconditions preconditions() const override {
    Preconditions p;
    p.fall_detection = false;
    return p;
  }
  void enter(SkillContext& ctx, const JohnnyState& s) override;
  void step(const JohnnyState&, JointTargets&, JointMask&) override {}
};

/// Latch the safety e-stop (torque off). Never interruptible; only ClearFaults leaves it.
class EStopSkill final : public Skill {
 public:
  std::string_view name() const override { return "estop"; }
  ResourceSet resources() const override { return kAllLimbs; }
  Interruptible interruptible() const override { return Interruptible::Never; }
  void enter(SkillContext& ctx, const JohnnyState&) override {
    if (ctx.estop) ctx.estop();
  }
  void step(const JohnnyState&, JointTargets&, JointMask&) override {}
};

/// Scripted motion: min-jerk between keyframes. Joints a keyframe doesn't list keep the previous frame's value;
/// joints no keyframe lists are not driven (so an arm gesture leaves the legs to another skill).
class KeyframeSkill : public Skill {
 public:
  struct Frame {
    double t = 0;  ///< s from skill start (strictly increasing)
    JointTargets q{};
    JointMask set{};
  };
  struct Spec {
    std::string name;
    std::vector<Frame> frames;
    PostureSet postures = kAnyPosture;
    std::optional<Posture> result;  ///< set -> a transition skill (done() at the last frame)
    bool fall_detection = true;
    Interruptible interruptible = Interruptible::Anytime;
    bool battery_not_critical = false;
    int cycle_frames = 0;  ///< > 0: a cyclic script (scoot); safe moments = cycle boundaries
  };
  explicit KeyframeSkill(Spec spec);
  /// JSON: {"name", "postures": ["Standing"], "result_posture": "Sitting", "fall_detection": false,
  ///        "interruptible": "anytime|safe_moment|never", "keyframes": [{"t": 1.0, "q": {"left-knee": 0.5}}]}
  static std::unique_ptr<KeyframeSkill> from_json(const std::string& json_text);
  static std::unique_ptr<KeyframeSkill> load_file(const std::string& path);

  std::string_view name() const override { return spec_.name; }
  ResourceSet resources() const override { return res_; }
  Preconditions preconditions() const override;
  Interruptible interruptible() const override {
    return spec_.cycle_frames > 0 ? Interruptible::SafeMoment : spec_.interruptible;
  }
  std::optional<Posture> result_posture() const override { return spec_.result; }
  void enter(SkillContext& ctx, const JohnnyState& s) override;
  void step(const JohnnyState& s, JointTargets& desired, JointMask& drive) override;
  bool done() const override { return spec_.result && t_ >= spec_.frames.back().t; }
  bool finished_motion() const { return t_ >= spec_.frames.back().t; }
  /// Cyclic scripts: finish the current cycle, then can_exit_now(). Others exit at once.
  void request_exit() override;
  bool can_exit_now() const override { return exit_at_ < 0 || t_ >= exit_at_ || finished_motion(); }
  const Spec& spec() const { return spec_; }

 private:
  Spec spec_;
  std::vector<JointTargets> full_;  ///< frames with carried-forward values
  JointMask mask_{};
  ResourceSet res_ = 0;
  JointTargets start_{};
  double t_ = 0, dt_ = 0.02;
  double exit_at_ = -1;
};

/// Lower the robot into a safe crouch over `duration` s and hold it. Fall detection off (it goes down on purpose).
/// The pose comes from the skills config (default: the squat reference at full depth, see SkillManager).
class SafeSitSkill final : public Skill {
 public:
  SafeSitSkill(JointTargets pose, double duration_s = 2.5) : pose_(pose), dur_(duration_s) {}
  std::string_view name() const override { return "safe_sit"; }
  ResourceSet resources() const override { return kAllLimbs; }
  Preconditions preconditions() const override {
    Preconditions p;  // from any upright posture (alert reactions start it directly, without this check)
    p.postures = posture_bit(Posture::Standing) | posture_bit(Posture::Walking) | posture_bit(Posture::Squatting) |
                 posture_bit(Posture::OneLeg) | posture_bit(Posture::Unknown);
    p.fall_detection = false;
    return p;
  }
  std::optional<Posture> result_posture() const override { return Posture::Sitting; }
  bool done() const override { return t_ >= dur_; }
  void enter(SkillContext& ctx, const JohnnyState& s) override;
  void step(const JohnnyState& s, JointTargets& desired, JointMask& drive) override;

 private:
  JointTargets pose_, start_{};
  JointMask mask_{};
  double dur_, t_ = 0, dt_ = 0.02;
};

}  // namespace johnny
