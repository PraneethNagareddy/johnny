#pragma once
// Lock-free single-writer / single-reader "latest value" buffer. The writer (RT thread) never blocks; the reader
// always gets the most recent complete value. T must be copyable (plain data).
#include <array>
#include <atomic>
#include <cstdint>

namespace johnny {

template <typename T>
class TripleBuffer {
 public:
  /// Writer: fill the back buffer, then publish.
  T& back() { return buf_[back_]; }
  void publish() {
    std::uint8_t prev = mid_.exchange(static_cast<std::uint8_t>(back_ | kFresh), std::memory_order_acq_rel);
    back_ = prev & kIndex;
  }
  void write(const T& v) {
    back() = v;
    publish();
  }
  /// Reader: true if a new value arrived since the last read (out = latest either way).
  bool read(T& out) {
    bool fresh = false;
    if (mid_.load(std::memory_order_acquire) & kFresh) {
      std::uint8_t prev = mid_.exchange(front_, std::memory_order_acq_rel);
      front_ = prev & kIndex;
      fresh = true;
    }
    out = buf_[front_];
    return fresh;
  }

 private:
  static constexpr std::uint8_t kIndex = 0x3, kFresh = 0x4;
  std::array<T, 3> buf_{};
  std::uint8_t back_ = 0, front_ = 1;
  std::atomic<std::uint8_t> mid_{2};
};

}  // namespace johnny
