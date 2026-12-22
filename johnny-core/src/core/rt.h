#pragma once
#include <string>

namespace johnny {

/// Best-effort real-time setup for the calling thread. Linux: mlockall, SCHED_FIFO at `priority`,
/// pin to `cpu` (-1 = no pinning). Elsewhere a no-op. Never fails hard: the report says what worked.
struct RtReport {
  bool memory_locked = false;
  bool fifo = false;
  bool pinned = false;
  std::string summary() const;
};
RtReport setup_realtime_thread(int priority, int cpu);

}  // namespace johnny
