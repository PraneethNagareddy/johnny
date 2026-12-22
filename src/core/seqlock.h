#pragma once
// Single-writer / multi-reader latest-value cell. The writer (RT or sensor thread) never blocks or waits; readers
// retry if they raced a write. T must be trivially copyable (plain data snapshot).
#include <atomic>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace johnny {

template <typename T>
class Seqlock {
  static_assert(std::is_trivially_copyable_v<T>);

 public:
  void store(const T& v) noexcept {
    std::uint64_t s = seq_.load(std::memory_order_relaxed);
    seq_.store(s + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    copy_in(v);
    std::atomic_thread_fence(std::memory_order_release);
    seq_.store(s + 2, std::memory_order_release);
  }
  T load() const noexcept {
    T out;
    for (;;) {
      std::uint64_t s0 = seq_.load(std::memory_order_acquire);
      if (s0 & 1) continue;
      copy_out(out);
      std::atomic_thread_fence(std::memory_order_acquire);
      if (seq_.load(std::memory_order_relaxed) == s0) return out;
    }
  }
  std::uint64_t version() const noexcept { return seq_.load(std::memory_order_acquire) / 2; }

 private:
  // byte-wise copies through atomic_ref-free volatile-free memcpy; fences above order them
  void copy_in(const T& v) noexcept { std::memcpy(static_cast<void*>(&data_), &v, sizeof(T)); }
  void copy_out(T& v) const noexcept { std::memcpy(static_cast<void*>(&v), &data_, sizeof(T)); }
  std::atomic<std::uint64_t> seq_{0};
  T data_{};
};

}  // namespace johnny
