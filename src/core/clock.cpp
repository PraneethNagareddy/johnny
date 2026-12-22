#include "core/clock.h"

#include <cerrno>
#include <ctime>

namespace johnny {

Nanos now_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<Nanos>(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

void sleep_until_ns(Nanos t) {
#if defined(__linux__)
  timespec ts{static_cast<time_t>(t / 1'000'000'000), static_cast<long>(t % 1'000'000'000)};
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
  }
#else
  // macOS has no clock_nanosleep: relative sleeps, re-checked (dev/mock use only)
  for (;;) {
    Nanos d = t - now_ns();
    if (d <= 0) return;
    timespec ts{static_cast<time_t>(d / 1'000'000'000), static_cast<long>(d % 1'000'000'000)};
    nanosleep(&ts, nullptr);
  }
#endif
}

}  // namespace johnny
