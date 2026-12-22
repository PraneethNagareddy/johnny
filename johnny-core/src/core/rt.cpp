#include "core/rt.h"

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif

namespace johnny {

std::string RtReport::summary() const {
  return std::string("mlockall=") + (memory_locked ? "yes" : "no") + " SCHED_FIFO=" + (fifo ? "yes" : "no") +
         " pinned=" + (pinned ? "yes" : "no");
}

RtReport setup_realtime_thread([[maybe_unused]] int priority, [[maybe_unused]] int cpu) {
  RtReport r;
#if defined(__linux__)
  r.memory_locked = mlockall(MCL_CURRENT | MCL_FUTURE) == 0;
  sched_param sp{};
  sp.sched_priority = priority;
  r.fifo = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) == 0;
  if (cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    r.pinned = pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
  }
#endif
  return r;
}

}  // namespace johnny
