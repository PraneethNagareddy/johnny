#pragma once
#include <array>
#include <cstdint>
#include <string_view>

#include "core/clock.h"

namespace johnny {

enum class AlertType : std::uint8_t {
  LowBattery, CriticalBattery, BatteryCutoff, BatteryOk, Charging, ChargingStopped,
  FellDown, StoodUp, Walking, Stopped, Sitting,
  ServoFault, ServoRecovered, ServoOverheat, ServoOverload, ImuFault, ImuRecovered, BusLost, BusRecovered,
  Overrun, OverrunRisk, SelfCollision, UnexpectedContact, EStop, TorqueOff, SkillChanged, Log,
  kCount
};
enum class Severity : std::uint8_t { Info, Warning, Critical };

std::string_view to_string(AlertType t);
std::string_view to_string(Severity s);

/// Plain-data alert (fixed-size, no allocation) so the RT thread can publish it.
struct Alert {
  AlertType type = AlertType::Log;
  Severity severity = Severity::Info;
  Nanos t = 0;
  std::array<char, 24> source{};   ///< component name, NUL-terminated
  int joint = -1;                  ///< MJCF index, -1 = n/a
  int servo_id = -1;
  double value = 0;                ///< voltage, temperature, tilt, ... (meaning depends on type)
  std::array<char, 64> text{};     ///< short human-readable detail

  static Alert make(AlertType type, Severity sev, std::string_view source, std::string_view text = {},
                    double value = 0, int joint = -1, int servo_id = -1);
  std::string_view source_sv() const { return source.data(); }
  std::string_view text_sv() const { return text.data(); }
};

/// Edge trigger for producers: an alert fires once on the transition, not every tick.
class EdgeTrigger {
 public:
  enum class Edge { None, Rising, Falling };
  Edge update(bool now) {
    if (now == state_) return Edge::None;
    state_ = now;
    return now ? Edge::Rising : Edge::Falling;
  }
  bool state() const { return state_; }

 private:
  bool state_ = false;
};

}  // namespace johnny
