#pragma once
// System-wide alert bus (publish / subscribe).
//  * publish() is lock-free and non-blocking (bounded MPSC queue): safe from the 50 Hz RT thread.
//  * A dispatcher thread calls the subscribers, so a slow subscriber can never stall the control loop.
//  * subscribe() returns an RAII Subscription: destroying it unsubscribes (and waits out a running callback).
// Safety-critical reactions (torque off on a fall, battery cutoff) happen inside the RT safety layer within one tick;
// alerts are the notification path, never the only protection.
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "alerts/alert.h"
#include "core/mpsc_queue.h"

namespace johnny {

class AlertBus;

class Subscription {
 public:
  Subscription() = default;
  Subscription(AlertBus* bus, std::uint64_t id) : bus_(bus), id_(id) {}
  Subscription(Subscription&& o) noexcept : bus_(o.bus_), id_(o.id_) { o.bus_ = nullptr; }
  Subscription& operator=(Subscription&& o) noexcept;
  Subscription(const Subscription&) = delete;
  Subscription& operator=(const Subscription&) = delete;
  ~Subscription() { reset(); }
  void reset();
  explicit operator bool() const { return bus_ != nullptr; }

 private:
  AlertBus* bus_ = nullptr;
  std::uint64_t id_ = 0;
};

class AlertBus {
 public:
  using Callback = std::function<void(const Alert&)>;
  using Filter = std::function<bool(const Alert&)>;

  explicit AlertBus(std::size_t capacity = 1024);
  ~AlertBus();
  AlertBus(const AlertBus&) = delete;
  AlertBus& operator=(const AlertBus&) = delete;

  /// Lock-free. Returns false (and counts a drop) if the queue is full.
  bool publish(const Alert& a) noexcept;

  [[nodiscard]] Subscription subscribe(AlertType type, Callback cb);
  [[nodiscard]] Subscription subscribe(Filter filter, Callback cb);
  [[nodiscard]] Subscription subscribe_all(Callback cb);
  /// Every alert at or above `min`.
  [[nodiscard]] Subscription subscribe_severity(Severity min, Callback cb);

  /// Start the dispatcher thread. Without it, call dispatch_pending() yourself (tests, single-threaded tools).
  void start();
  void stop();
  /// Deliver everything queued so far on the calling thread. Returns the number of alerts delivered.
  std::size_t dispatch_pending();

  std::size_t dropped() const { return queue_.dropped(); }
  std::uint64_t published() const { return published_.load(std::memory_order_relaxed); }

 private:
  friend class Subscription;
  void unsubscribe(std::uint64_t id);
  void run();

  struct Sub {
    std::uint64_t id;
    Filter filter;
    Callback cb;
    std::atomic<bool> active{true};
  };
  MpscQueue<Alert> queue_;
  std::mutex sub_mu_;   ///< guards subs_ (never touched by publishers)
  std::mutex deliver_mu_;  ///< held while callbacks run; unsubscribe takes it to wait out a running callback
  std::vector<std::shared_ptr<Sub>> subs_;
  std::uint64_t next_id_ = 1;
  std::atomic<std::uint64_t> published_{0};
  std::atomic<std::uint32_t> wake_{0};
  std::atomic<bool> running_{false};
  std::thread th_;
  std::thread::id dispatcher_id_{};
};

}  // namespace johnny
