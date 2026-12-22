#pragma once
// Commands from Studio / ROS 2 / tools into the RT loop (lock-free MPSC queue, drained at the start of each tick).
#include <array>
#include <cstdint>

#include "joints/joint_map.h"

namespace johnny {

struct Command {
  enum class Kind : std::uint8_t {
    EStop,        ///< torque off now, latched
    ClearFaults,  ///< clear latched safety faults (operator action), back to Monitor
    Monitor,      ///< read only: no goal writes, torque untouched
    Hold,         ///< torque on, hold the pose measured now
    TorqueOff,    ///< torque off (not latched), back to Monitor
    Velocity,     ///< walking command (consumed by the skill layer); decays to 0 if not refreshed in 0.5 s
    Skill,        ///< SkillManager::request(skill, params); switches the loop to the skill manager
    SkillStop,    ///< stop the active skill safely (walk: zero velocity and stand; others: hold)
    // Studio / operator motion (OperatorSource; refused while a skill that can't be taken over is running)
    OperatorJoints,  ///< targets q[j] for the joints in `mask`; torque_on: torque those joints on (at present first)
    OperatorTorque,  ///< torque_on true / false for the joints in `mask` (off: no longer driven)
    OperatorHold,    ///< hold where we are: the torqued joints keep their measured pose (Studio "stop")
  };
  Kind kind = Kind::Monitor;
  double vx = 0, vy = 0, yaw = 0;
  // Skill parameters (Kind::Skill)
  std::array<char, 24> skill{};
  double depth = 0;  ///< squat depth 0..1
  int side = 0;      ///< oneleg: +1 stand on left, -1 stand on right, 0 both feet
  std::uint32_t req_id = 0;  ///< echoed in SkillStatus::last_req_id (GoalManager correlation)
  // Operator* parameters
  std::array<double, kNumJoints> q{};  ///< MJCF rad
  std::uint32_t mask = 0;              ///< bit j = MJCF joint j
  bool torque_on = false;

  static Command make_skill(const char* name, double vx = 0, double vy = 0, double yaw = 0, double depth = 0,
                            int side = 0) {
    Command c;
    c.kind = Kind::Skill;
    for (std::size_t i = 0; name[i] && i + 1 < c.skill.size(); ++i) c.skill[i] = name[i];
    c.vx = vx;
    c.vy = vy;
    c.yaw = yaw;
    c.depth = depth;
    c.side = side;
    return c;
  }
};

}  // namespace johnny
