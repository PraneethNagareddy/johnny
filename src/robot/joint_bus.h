#pragma once
// JointBus: the batching layer between the Joints and the STS bus. Per control tick:
//   readFast()   one SYNC_READ of position + speed (56..59) for every enabled joint
//   writeTargets() one SYNC_WRITE of goal position (42) from Joint::target()
//   readSlow()   SYNC_READ of load/voltage/temperature/status/current (60..70) for a few joints, round robin
// A servo that missed Servo::kMissLimit reads in a row is polled once a second only, so a dead servo does not cost
// a timeout every tick. No allocation per tick.
#include <array>
#include <memory>
#include <vector>

#include "bus/sts_bus.h"
#include "robot/joint.h"

namespace johnny {

using JointArray = std::array<Joint*, kNumJoints>;  ///< MJCF order
using JointMask = std::array<bool, kNumJoints>;
using JointTargets = std::array<double, kNumJoints>;  ///< MJCF rad

constexpr JointMask all_joints() {
  JointMask m{};
  for (auto& b : m) b = true;
  return m;
}

class JointBus {
 public:
  JointBus(sts::StsBus& bus, const JointArray& joints, double dt_nominal = 0.02);

  /// Returns the number of joints with a fresh position.
  int readFast();
  int readSlow(int count = 3);
  void writeTargets(const JointMask& mask = all_joints());
  void setTorque(bool on, const JointMask& mask = all_joints());
  /// acc (41) = 0 and goal speed (46) = 0: no ramp, no speed cap (matches the sim's servo model).
  void prepareForControl();

  sts::StsBus& bus() { return bus_; }
  Nanos lastReadTime() const { return t_read_; }
  const std::vector<int>& enabled() const { return enabled_; }

 private:
  void collect_ids(const JointMask& mask);
  sts::StsBus& bus_;
  JointArray joints_;
  double dt_;
  std::vector<int> enabled_;
  std::array<Nanos, kNumJoints> last_try_{};
  std::size_t slow_cursor_ = 0;
  Nanos t_read_ = 0;
  std::vector<std::uint8_t> ids_, buf_, wbuf_;
  std::array<int, kNumJoints> which_{};
  std::unique_ptr<bool[]> ok_;
};

}  // namespace johnny
