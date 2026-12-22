#pragma once
// Joint layer: MJCF joint index <-> servo, loaded from johnny-studio's robot_config.json (same schema; unknown keys
// ignored, so Studio and the core can share one file). All angles in MJCF coordinates (radians).
//   q_mjcf = sign * (ticks - zero_ticks) * 2*pi/4096          zero_ticks = raw ticks at MJCF q = 0
// After EEPROM calibration in the SQUARE pose (Studio "Mark zero", method servo) the servo reads 2048 there, and
//   zero_ticks = 2048 - sign * square_deg * 4096/360
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace johnny {

constexpr int kNumJoints = 18;

/// MJCF joint order = policy action/obs order (johnny_e1.xml).
/// NOTE the naming quirk: "hip-yaw" rotates about the FORWARD axis (abduction), "hip-roll" about the VERTICAL axis.
constexpr std::array<std::string_view, kNumJoints> kMjcfJointNames{
    "right-arm-roll", "right-arm-pitch", "right-arm-elbow", "left-arm-roll", "left-arm-pitch", "left-arm-elbow",
    "left-hip-yaw",   "left-hip-roll",   "left-hip-pitch",  "left-knee",     "left-ankle-pitch", "left-ankle-roll",
    "right-hip-yaw",  "right-hip-roll",  "right-hip-pitch", "right-knee",    "right-ankle-pitch", "right-ankle-roll"};

int mjcf_index(std::string_view name);  ///< -1 if unknown
constexpr bool is_leg_joint(int idx) { return idx >= 6; }

struct JointConfig {
  std::string name;
  int index = -1;  ///< MJCF index
  bool present = false;  ///< listed in the config file
  int id = -1;
  std::string bus = "main";
  int sign = 1;
  double zero_ticks = 2048;
  double min_rad = 0, max_rad = 0;
  double square_rad = 0;
  std::optional<double> startup_rad, rest_rad;
  bool disabled = false;  ///< core extension: excluded from every bus transaction (e.g. a servo that jams the bus)

  double ticks_to_rad(double ticks) const;
  /// Clamps q to [min_rad, max_rad], then to the servo's single-turn range 0..4095.
  int rad_to_ticks(double q) const;
  double clamp(double q) const;
  /// zero_ticks implied by EEPROM calibration in the square pose (servo reads 2048 at square).
  double square_calibrated_zero() const;
};

struct BusConfig {
  std::string name, port;
  int baud = 1'000'000;
};
struct ImuConfig {
  int i2c_bus = 1;
  int address = 0x68;
  std::array<double, 3> mount_rpy_deg{0, 0, 0};
};
struct PowerConfig {
  int i2c_bus = 1;
  int address = 0x40;
  double shunt_ohm = 0.002;
};

struct RobotConfig {
  std::vector<BusConfig> buses;
  ImuConfig imu;
  PowerConfig ina226;
  std::array<JointConfig, kNumJoints> joints;  ///< MJCF order
  std::vector<std::string> warnings;           ///< non-fatal problems found while loading

  static RobotConfig load_file(const std::string& path);
  static RobotConfig parse(std::string_view json_text);

  /// MJCF indices of joints that are present and not disabled.
  std::vector<int> active_joints() const;
  const JointConfig* by_id(int id) const;
};

}  // namespace johnny
