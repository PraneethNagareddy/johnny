#pragma once
// config/rt_loop.json: what runs inside the 50 Hz loop (per-stage enable / decimation / budget) and the threads
// outside it, in one place.
//   { "hz": 50,
//     "rt_loop": { "name": "rt_loop", "children": [ { "name": "safety", "enabled": true, "children": [
//                  { "name": "self_collision", "enabled": false, "every_n_ticks": 1, "params": {"mode": "alert"} } ] } ] },
//     "threads": { "imu": { "enabled": true, "rate_hz": 400 }, "battery": { "enabled": true, "rate_hz": 10 },
//                  "alerts": { "enabled": true }, "telemetry": { "enabled": true } },
//     "overrun_risk_fraction": 0.8 }
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

#include "control/pipeline.h"

namespace johnny {

struct ThreadConfig {
  bool enabled = true;
  double rate_hz = 0;  ///< 0 = component default
};

struct RtLoopConfig {
  double hz = 50;
  nlohmann::json tree = nlohmann::json::object();  ///< the "rt_loop" node
  ThreadConfig imu{true, 400}, battery{true, 10}, alerts{true, 0}, telemetry{true, 0};
  double overrun_risk_fraction = 0.8;

  static RtLoopConfig load_file(const std::string& path);
  static RtLoopConfig parse(const std::string& json_text);
};

}  // namespace johnny
