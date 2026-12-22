#pragma once
// Skill: one behaviour of Johnny (walk, squat, a gesture, hold ...). Skills are run by the SkillManager, which is the
// only entry for Studio / planner / ROS 2 requests. See ARCHITECTURE.md §9.
//  * resources(): which limb groups the skill drives. Skills run in parallel only with disjoint resources.
//  * preconditions() / canRun(): posture, battery, faults, IMU, tilt; canRun returns the reasons it can't run.
//  * enter / step / done / exit; interruptible(); request_exit() + can_exit_now() for "switch at a safe moment".
//  * transition skills (get up, sit down ...) finish by themselves and leave the robot in result_posture().
// All calls happen on the RT thread. step() must not allocate.
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

#include "control/command.h"
#include "control/servo_guard.h"
#include "robot/johnny_state.h"
#include "robot/joint_bus.h"

namespace johnny {

class Robot;
class AlertBus;

// ---- resources
enum Resource : std::uint8_t { kRightArm = 1, kLeftArm = 2, kLeftLeg = 4, kRightLeg = 8 };
using ResourceSet = std::uint8_t;
constexpr ResourceSet kArms = kRightArm | kLeftArm;
constexpr ResourceSet kLegs = kLeftLeg | kRightLeg;
constexpr ResourceSet kAllLimbs = kArms | kLegs;
/// MJCF joints of a resource set: right arm 0-2, left arm 3-5, left leg 6-11, right leg 12-17.
JointMask joints_of(ResourceSet r);
ResourceSet resources_of(const JointMask& m);
std::string resources_to_string(ResourceSet r);
ResourceSet parse_resource(std::string_view name);  ///< "LeftArm", "RightLeg", "Arms", "Legs", "All"

// ---- postures as a set
using PostureSet = std::uint32_t;
constexpr PostureSet posture_bit(Posture p) { return 1u << static_cast<unsigned>(p); }
constexpr PostureSet kAnyPosture = 0xffffffffu;
constexpr PostureSet kUpright = posture_bit(Posture::Standing) | posture_bit(Posture::Walking);
constexpr PostureSet kLying =
    posture_bit(Posture::LyingFaceUp) | posture_bit(Posture::LyingFaceDown) | posture_bit(Posture::LyingSide) |
    posture_bit(Posture::Fallen);
std::optional<Posture> parse_posture(std::string_view name);

struct Preconditions {
  PostureSet postures = kAnyPosture;
  bool battery_not_critical = false;  ///< refuse when BatteryManager says critically low
  bool battery_not_low = false;
  bool imu_ok = false;                ///< IMU fresh
  bool no_fault_in_resources = false; ///< every joint of the resources online without error
  bool calibrated = false;            ///< every joint of the resources square-calibrated
  double max_tilt_deg = 180;          ///< tilt from upright
  bool fall_detection = true;         ///< safety fall detector while this skill runs
};

/// canRun() result: ok, or up to 4 human-readable reasons (fixed size: no allocation).
struct Readiness {
  bool ok = true;
  int n = 0;
  std::array<std::array<char, 64>, 4> reasons{};
  void fail(const char* fmt, ...);
  std::string str() const;  ///< "reason; reason" (not for the RT path)
};

enum class Interruptible : std::uint8_t {
  Anytime,     ///< can be replaced immediately
  SafeMoment,  ///< request_exit(), then wait for can_exit_now()
  Never,       ///< only EStop / safety interrupts (e.g. get-up mid-roll); requests are queued
};

/// Parameters of a request (from Command::Skill or a Goal).
struct SkillParams {
  double vx = 0, vy = 0, yaw = 0;  ///< walk / run velocity command
  double depth = 0;                ///< squat 0..1
  int side = 0;                    ///< oneleg: +1 stand on left, -1 stand on right, 0 both feet
};

/// What a skill may touch when entering / exiting (RT thread).
struct SkillContext {
  Robot* robot = nullptr;
  std::function<void()> estop;  ///< latch the safety e-stop
  double dt = 0.02;
};

class Skill {
 public:
  virtual ~Skill() = default;
  virtual std::string_view name() const = 0;
  virtual ResourceSet resources() const = 0;
  virtual Preconditions preconditions() const { return {}; }
  /// Default: checks preconditions() against the state. Subclasses add their own reasons.
  virtual Readiness canRun(const JohnnyState& s) const;

  /// New parameters (also while active). Returns true if a value was clamped to the trained range.
  virtual bool set_params(const SkillParams&) { return false; }
  virtual void enter(SkillContext& ctx, const JohnnyState& s) = 0;
  /// Desired targets for the skill's joints only; sets drive[j] for the joints it commands.
  virtual void step(const JohnnyState& s, JointTargets& desired, JointMask& drive) = 0;
  virtual bool done() const { return false; }
  virtual bool failed() const { return false; }
  virtual std::string_view failure() const { return {}; }
  virtual void exit(SkillContext&) {}

  virtual Interruptible interruptible() const { return Interruptible::Anytime; }
  virtual void request_exit() {}
  virtual bool can_exit_now() const { return true; }

  virtual bool learned() const { return false; }  ///< RL policy: self-collision alerts only
  /// Transition skills finish by themselves (done()) and leave the robot in this posture.
  virtual std::optional<Posture> result_posture() const { return std::nullopt; }
  /// Safety clamp while active (policy ctrl range). False = the robot_config limits.
  virtual bool limits(JointTargets& /*lo*/, JointTargets& /*hi*/) const { return false; }
  /// Safety rate limit while active (rad/s); 0 = the configured value.
  virtual double rate_limit_rad_s() const { return 0; }
  /// Changes whenever limits() would return something different.
  virtual std::uint32_t limits_version() const { return 0; }
  /// Servo guard / contact expectations (config/skills.json "guards" overrides the default):
  /// default policy = alert-only, arms not checked; scripted = ease, arms checked.
  GuardProfile guard_profile() const { return guard_ ? *guard_ : default_guard_profile(); }
  virtual GuardProfile default_guard_profile() const { return GuardProfile{}; }
  void set_guard_profile(const GuardProfile& g) { guard_ = g; }

 private:
  std::optional<GuardProfile> guard_;
};

}  // namespace johnny
