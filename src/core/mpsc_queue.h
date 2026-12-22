#pragma once
// Bounded lock-free multi-producer / single-consumer queue (Vyukov's bounded MPMC algorithm, used with one
// consumer). push() never blocks and never allocates, so the 50 Hz RT thread can publish safely; when full it
// fails and the caller counts a drop.
#include <atomic>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace johnny {

template <typename T>
class MpscQueue {
  static_assert(std::is_nothrow_move_constructible_v<T>);

 public:
  explicit MpscQueue(std::size_t capacity_pow2 = 1024) : mask_(capacity_pow2 - 1), cells_(new Cell[capacity_pow2]) {
    if (capacity_pow2 < 2 || (capacity_pow2 & mask_) != 0) throw std::invalid_argument("capacity must be 2^n");
    for (std::size_t i = 0; i < capacity_pow2; ++i) cells_[i].seq.store(i, std::memory_order_relaxed);
  }

  bool push(T v) noexcept {
    std::size_t pos = head_.load(std::memory_order_relaxed);
    for (;;) {
      Cell& c = cells_[pos & mask_];
      std::size_t seq = c.seq.load(std::memory_order_acquire);
      auto diff = static_cast<std::ptrdiff_t>(seq) - static_cast<std::ptrdiff_t>(pos);
      if (diff == 0) {
        if (head_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
          c.value = std::move(v);
          c.seq.store(pos + 1, std::memory_order_release);
          return true;
        }
      } else if (diff < 0) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return false;  // full
      } else {
        pos = head_.load(std::memory_order_relaxed);
      }
    }
  }

  std::optional<T> pop() noexcept {
    Cell& c = cells_[tail_ & mask_];
    std::size_t seq = c.seq.load(std::memory_order_acquire);
    if (static_cast<std::ptrdiff_t>(seq) - static_cast<std::ptrdiff_t>(tail_ + 1) < 0) return std::nullopt;
    T v = std::move(c.value);
    c.seq.store(tail_ + mask_ + 1, std::memory_order_release);
    ++tail_;
    return v;
  }

  std::size_t dropped() const noexcept { return dropped_.load(std::memory_order_relaxed); }

 private:
  struct Cell {
    std::atomic<std::size_t> seq;
    T value{};
  };
  const std::size_t mask_;
  std::unique_ptr<Cell[]> cells_;
  alignas(64) std::atomic<std::size_t> head_{0};
  alignas(64) std::size_t tail_ = 0;  // consumer only
  std::atomic<std::size_t> dropped_{0};
};

}  // namespace johnny
