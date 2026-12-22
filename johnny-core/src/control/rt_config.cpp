#include "control/rt_config.h"

#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>

namespace johnny {

RtLoopConfig RtLoopConfig::load_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return parse(ss.str());
}

RtLoopConfig RtLoopConfig::parse(const std::string& text) {
  using nlohmann::json;
  json j = json::parse(text);
  RtLoopConfig c;
  c.hz = j.value("hz", 50.0);
  c.overrun_risk_fraction = j.value("overrun_risk_fraction", 0.8);
  if (j.contains("rt_loop")) c.tree = j["rt_loop"];
  auto thread = [&](const char* k, ThreadConfig& t) {
    if (j.contains("threads") && j["threads"].contains(k)) {
      auto& x = j["threads"][k];
      t.enabled = x.value("enabled", t.enabled);
      t.rate_hz = x.value("rate_hz", t.rate_hz);
    }
  };
  thread("imu", c.imu);
  thread("battery", c.battery);
  thread("alerts", c.alerts);
  thread("telemetry", c.telemetry);
  return c;
}

}  // namespace johnny
