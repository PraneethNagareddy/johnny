#pragma once
#include <cstdint>

namespace johnny {

using Nanos = std::int64_t;

/// CLOCK_MONOTONIC in nanoseconds.
Nanos now_ns();
/// Sleep until an absolute CLOCK_MONOTONIC time (clock_nanosleep TIMER_ABSTIME on Linux).
void sleep_until_ns(Nanos t);

constexpr double ns_to_s(Nanos ns) { return static_cast<double>(ns) * 1e-9; }
constexpr double ns_to_us(Nanos ns) { return static_cast<double>(ns) * 1e-3; }
constexpr Nanos s_to_ns(double s) { return static_cast<Nanos>(s * 1e9); }

}  // namespace johnny
