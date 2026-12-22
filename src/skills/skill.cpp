#include "skills/skill.h"

#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>

namespace johnny {

JointMask joints_of(ResourceSet r) {
  JointMask m{};
  for (int j = 0; j < kNumJoints; ++j) {
    ResourceSet need = j < 3 ? kRightArm : j < 6 ? kLeftArm : j < 12 ? kLeftLeg : kRightLeg;
    m[j] = (r & need) != 0;
  }
  return m;
}

ResourceSet resources_of(const JointMask& m) {
  ResourceSet r = 0;
  for (int j = 0; j < kNumJoints; ++j)
    if (m[j]) r |= j < 3 ? kRightArm : j < 6 ? kLeftArm : j < 12 ? kLeftLeg : kRightLeg;
  return r;
}

std::string resources_to_string(ResourceSet r) {
  std::string s;
  auto add = [&](const char* n) { s += (s.empty() ? "" : "|") + std::string(n); };
  if (r & kRightArm) add("RightArm");
  if (r & kLeftArm) add("LeftArm");
  if (r & kLeftLeg) add("LeftLeg");
  if (r & kRightLeg) add("RightLeg");
  return s.empty() ? "none" : s;
}

ResourceSet parse_resource(std::string_view n) {
  if (n == "RightArm") return kRightArm;
  if (n == "LeftArm") return kLeftArm;
  if (n == "LeftLeg") return kLeftLeg;
  if (n == "RightLeg") return kRightLeg;
  if (n == "Arms") return kArms;
  if (n == "Legs") return kLegs;
  if (n == "All") return kAllLimbs;
  return 0;
}

std::optional<Posture> parse_posture(std::string_view n) {
  // "LyingFaceUp", "lying_face_up" and "lyingfaceup" all match
  auto norm = [](std::string_view v) {
    std::string o;
    for (char c : v)
      if (c != '_') o += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return o;
  };
  const std::string want = norm(n);
  for (int i = 0; i < kNumPostures; ++i)
    if (norm(to_string(static_cast<Posture>(i))) == want) return static_cast<Posture>(i);
  return std::nullopt;
}

void Readiness::fail(const char* fmt, ...) {
  ok = false;
  if (n >= static_cast<int>(reasons.size())) return;
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(reasons[n].data(), reasons[n].size(), fmt, ap);
  va_end(ap);
  ++n;
}

std::string Readiness::str() const {
  std::string s;
  for (int i = 0; i < n; ++i) s += (i ? "; " : "") + std::string(reasons[i].data());
  return s;
}

Readiness Skill::canRun(const JohnnyState& s) const {
  Readiness r;
  const Preconditions p = preconditions();
  if (!(p.postures & posture_bit(s.posture))) r.fail("posture %s not allowed", std::string(to_string(s.posture)).c_str());
  if (p.battery_not_critical && s.battery.critical) r.fail("battery critical (%.2f V)", s.battery.voltage);
  if (p.battery_not_low && s.battery.low) r.fail("battery low (%.2f V)", s.battery.voltage);
  if (p.imu_ok && !s.imu.ok) r.fail("IMU not ok");
  if (s.tilt_deg > p.max_tilt_deg) r.fail("tilt %.1f deg > %.1f", s.tilt_deg, p.max_tilt_deg);
  if (p.no_fault_in_resources || p.calibrated) {
    JointMask m = joints_of(resources());
    for (int j = 0; j < kNumJoints; ++j) {
      if (!m[j]) continue;
      if (p.no_fault_in_resources && (s.faulty_joints >> j & 1u)) {
        r.fail("joint %s fault", std::string(kMjcfJointNames[j]).c_str());
        break;
      }
    }
  }
  return r;
}

}  // namespace johnny
