#include "joints/joint_map.h"

#include <cmath>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <numbers>
#include <sstream>
#include <stdexcept>

namespace johnny {
namespace {
constexpr double kTicksPerRad = 4096.0 / (2.0 * std::numbers::pi);
double deg2rad(double d) { return d * std::numbers::pi / 180.0; }
}  // namespace

int mjcf_index(std::string_view name) {
  for (int i = 0; i < kNumJoints; ++i)
    if (kMjcfJointNames[i] == name) return i;
  return -1;
}

double JointConfig::ticks_to_rad(double ticks) const { return sign * (ticks - zero_ticks) / kTicksPerRad; }

double JointConfig::clamp(double q) const { return std::fmin(std::fmax(q, min_rad), max_rad); }

int JointConfig::rad_to_ticks(double q) const {
  long t = std::lround(zero_ticks + sign * clamp(q) * kTicksPerRad);
  return static_cast<int>(std::min(4095L, std::max(0L, t)));
}

double JointConfig::square_calibrated_zero() const { return std::round(2048.0 - sign * square_rad * kTicksPerRad); }

RobotConfig RobotConfig::load_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open config " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return parse(ss.str());
}

RobotConfig RobotConfig::parse(std::string_view text) {
  using nlohmann::json;
  json j = json::parse(text);
  RobotConfig c;
  for (int i = 0; i < kNumJoints; ++i) {
    c.joints[i].name = std::string(kMjcfJointNames[i]);
    c.joints[i].index = i;
  }
  if (j.contains("buses"))
    for (auto& [name, b] : j["buses"].items())
      c.buses.push_back({name, b.value("port", ""), b.value("baud", 1'000'000)});
  if (j.contains("imu")) {
    auto& m = j["imu"];
    c.imu.i2c_bus = m.value("i2c_bus", 1);
    c.imu.address = m.value("address", 0x68);
    if (m.contains("mount_rpy_deg"))
      for (int k = 0; k < 3; ++k) c.imu.mount_rpy_deg[k] = m["mount_rpy_deg"].at(k).get<double>();
  }
  if (j.contains("ina226")) {
    auto& m = j["ina226"];
    c.ina226.i2c_bus = m.value("i2c_bus", 1);
    c.ina226.address = m.value("address", 0x40);
    c.ina226.shunt_ohm = m.value("shunt_ohm", 0.002);
  }
  std::map<int, std::string> ids;
  for (auto& jj : j.at("joints")) {
    std::string name = jj.at("name");
    int idx = mjcf_index(name);
    if (idx < 0) {
      c.warnings.push_back("joint '" + name + "' is not an MJCF joint: ignored");
      continue;
    }
    JointConfig& jc = c.joints[idx];
    if (jc.present) throw std::runtime_error("joint '" + name + "' listed twice");
    jc.present = true;
    jc.id = jj.at("id");
    jc.bus = jj.value("bus", "main");
    jc.sign = jj.value("sign", 1);
    if (jc.sign != 1 && jc.sign != -1) throw std::runtime_error("joint '" + name + "': sign must be +1 or -1");
    jc.zero_ticks = jj.value("zero_ticks", 2048.0);
    jc.min_rad = deg2rad(jj.value("min_deg", -180.0));
    jc.max_rad = deg2rad(jj.value("max_deg", 180.0));
    if (jc.min_rad > jc.max_rad) throw std::runtime_error("joint '" + name + "': min_deg > max_deg");
    jc.square_rad = deg2rad(jj.value("square_deg", 0.0));
    if (jj.contains("startup_deg") && !jj["startup_deg"].is_null()) jc.startup_rad = deg2rad(jj["startup_deg"].get<double>());
    if (jj.contains("rest_deg") && !jj["rest_deg"].is_null()) jc.rest_rad = deg2rad(jj["rest_deg"].get<double>());
    jc.disabled = jj.value("disabled", false);
    if (auto [it, fresh] = ids.emplace(jc.id, name); !fresh)
      throw std::runtime_error("servo id " + std::to_string(jc.id) + " used by both '" + it->second + "' and '" + name + "'");
    if (std::abs(jc.zero_ticks - jc.square_calibrated_zero()) > 1.0)
      c.warnings.push_back("joint '" + name + "': zero_ticks " + std::to_string(static_cast<int>(jc.zero_ticks)) +
                           " != EEPROM-square value " + std::to_string(static_cast<int>(jc.square_calibrated_zero())) +
                           " (software zero, or not calibrated yet)");
  }
  for (auto& jc : c.joints)
    if (!jc.present) c.warnings.push_back("joint '" + jc.name + "' missing from config");
  return c;
}

std::vector<int> RobotConfig::active_joints() const {
  std::vector<int> v;
  for (auto& jc : joints)
    if (jc.present && !jc.disabled) v.push_back(jc.index);
  return v;
}

const JointConfig* RobotConfig::by_id(int id) const {
  for (auto& jc : joints)
    if (jc.present && jc.id == id) return &jc;
  return nullptr;
}

}  // namespace johnny
