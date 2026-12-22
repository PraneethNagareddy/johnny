#pragma once
// JohnnyState: the immutable per-tick snapshot built by the StateEstimator (single source of truth for "what is
// Johnny doing and in what condition"). Plain data, so it can go through a seqlock / lock-free queue.
#include <array>
#include <cstdint>
#include <string_view>

#include "joints/joint_map.h"
#include "robot/battery_manager.h"
#include "robot/imu.h"

namespace johnny {

enum class Posture : std::uint8_t {
  Unknown, Standing, Walking, Squatting, OneLeg, Sitting, LyingFaceUp, LyingFaceDown,
  Fallen,     ///< safety fall latch (until ClearFaults)
  Falling,    ///< in the air / tipping: tilt > 25 deg and |gyro| > 0.3 rad/s (classifier, not latched)
  LyingSide,  ///< lying on the left or right side
};
constexpr int kNumPostures = static_cast<int>(Posture::LyingSide) + 1;
enum class Motion : std::uint8_t { Still, Moving };
enum class Health : std::uint8_t { Ok, Degraded, Fault };

std::string_view to_string(Posture p);
std::string_view to_string(Motion m);
std::string_view to_string(Health h);

struct JohnnyState {
  std::uint64_t tick = 0;
  Nanos t = 0;        ///< tick start
  Nanos t_obs = 0;    ///< servo positions read (end of the fast SYNC_READ)
  Nanos t_write = 0;  ///< goal SYNC_WRITE done (previous stage of this tick)

  // ---- raw
  std::array<double, kNumJoints> q{}, dq{}, target{}, load{};
  std::array<bool, kNumJoints> online{}, enabled{}, torque{};
  std::array<std::int16_t, kNumJoints> temp_c{};
  std::array<std::uint32_t, kNumJoints> slow_seq{};     ///< per joint: accepted slow reads (a new temp_c sample)
  std::array<std::uint32_t, kNumJoints> slow_errors{};  ///< per joint: slow replies dropped as implausible
  std::array<std::uint8_t, kNumJoints> servo_status{};
  std::array<std::int16_t, kNumJoints> ticks{}, goal_ticks{};  ///< raw present / commanded goal position
  std::array<float, kNumJoints> servo_v{}, servo_a{};          ///< servo supply V, current A (slow read)
  std::uint32_t moving_joints = 0;                             ///< bit j = servo "moving" flag
  std::uint64_t bus_errors = 0;                                ///< timeouts + missing replies + servo errors
  ImuState imu;
  bool imu_fresh = false;  ///< sample younger than 5 ms at estimation time
  BatteryStatus battery;
  std::uint32_t safety_flags = 0;
  double tilt_deg = 0;
  std::uint32_t self_collision_pairs = 0;   ///< colliding link pairs in this tick's target pose
  double self_collision_min_dist = 0;       ///< m (< 0 = penetration)
  std::uint64_t self_collision_ticks = 0;   ///< ticks with a collision since the active source started

  // ---- kinematics (estimation/foot_contact; needs kinematics.json)
  bool kin_valid = false;
  bool contact_l = false, contact_r = false;
  double contact_conf = 0;                ///< 0..1
  double foot_h_l = 0, foot_h_r = 0;      ///< lowest sole point above the ground (m)
  std::array<double, 3> com_b{};          ///< whole-robot COM, base frame (m)
  double com_h = 0;                       ///< COM height above the lowest sole point, along gravity (m)
  bool odom_valid = false;                ///< leg odometry (stance foot FK); approximate, see leg_odometry.h
  double odom_fwd = 0, odom_lat = 0;      ///< m/s along fwd_b / left_b, filtered
  double odom_x = 0, odom_y = 0;          ///< m, world x-y track (IMU yaw), drifts

  // ---- derived
  Posture posture = Posture::Unknown;
  Motion motion = Motion::Still;
  Health health = Health::Ok;
  std::uint32_t faulty_joints = 0;  ///< bit j = MJCF joint j enabled but offline / status error
  std::uint32_t hot_joints = 0;     ///< bit j = temperature >= warn
  std::uint32_t contact_joints = 0; ///< estimation/unexpected_contact: bit j = arm joint blocked / hit
  std::uint8_t contact_kind = 0;    ///< ContactDetector::Kind bits (blocked 1, hit 2, bump 4)
  std::array<char, 24> active_skill{};

  // ---- loop timing (us)
  float read_us = 0, compute_us = 0, write_us = 0, slow_us = 0, period_us = 0;
  std::uint32_t overruns = 0;

  std::string_view skill() const { return active_skill.data(); }
};

}  // namespace johnny
