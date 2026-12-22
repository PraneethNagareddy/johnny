#include "alerts/alert_bus.h"

#include <algorithm>
#include <cstring>

namespace johnny {

std::string_view to_string(AlertType t) {
  static constexpr std::string_view names[] = {
      "low_battery", "critical_battery", "battery_cutoff", "battery_ok", "charging", "charging_stopped",
      "fell_down", "stood_up", "walking", "stopped", "sitting",
      "servo_fault", "servo_recovered", "servo_overheat", "servo_overload", "imu_fault", "imu_recovered", "bus_lost", "bus_recovered",
      "overrun", "overrun_risk", "self_collision", "unexpected_contact", "estop", "torque_off", "skill_changed", "log"};
  static_assert(std::size(names) == static_cast<std::size_t>(AlertType::kCount));
  auto i = static_cast<std::size_t>(t);
  return i < std::size(names) ? names[i] : "unknown";
}

std::string_view to_string(Severity s) {
  switch (s) {
    case Severity::Info: return "info";
    case Severity::Warning: return "warning";
    case Severity::Critical: return "critical";
  }
  return "unknown";
}

Alert Alert::make(AlertType type, Severity sev, std::string_view source, std::string_view text, double value,
                  int joint, int servo_id) {
  Alert a;
  a.type = type;
  a.severity = sev;
  a.t = now_ns();
  a.value = value;
  a.joint = joint;
  a.servo_id = servo_id;
  std::memcpy(a.source.data(), source.data(), std::min(source.size(), a.source.size() - 1));
  std::memcpy(a.text.data(), text.data(), std::min(text.size(), a.text.size() - 1));
  return a;
}

Subscription& Subscription::operator=(Subscription&& o) noexcept {
  if (this != &o) {
    reset();
    bus_ = o.bus_;
    id_ = o.id_;
    o.bus_ = nullptr;
  }
  return *this;
}

void Subscription::reset() {
  if (bus_) bus_->unsubscribe(id_);
  bus_ = nullptr;
}

AlertBus::AlertBus(std::size_t capacity) : queue_(capacity) {}
AlertBus::~AlertBus() { stop(); }

bool AlertBus::publish(const Alert& a) noexcept {
  if (!queue_.push(a)) return false;
  published_.fetch_add(1, std::memory_order_relaxed);
  wake_.fetch_add(1, std::memory_order_release);
  wake_.notify_one();
  return true;
}

Subscription AlertBus::subscribe(Filter filter, Callback cb) {
  std::lock_guard lk(sub_mu_);
  std::uint64_t id = next_id_++;
  auto sub = std::make_shared<Sub>();
  sub->id = id;
  sub->filter = std::move(filter);
  sub->cb = std::move(cb);
  subs_.push_back(std::move(sub));
  return Subscription(this, id);
}

Subscription AlertBus::subscribe(AlertType type, Callback cb) {
  return subscribe([type](const Alert& a) { return a.type == type; }, std::move(cb));
}
Subscription AlertBus::subscribe_all(Callback cb) {
  return subscribe([](const Alert&) { return true; }, std::move(cb));
}
Subscription AlertBus::subscribe_severity(Severity min, Callback cb) {
  return subscribe([min](const Alert& a) { return a.severity >= min; }, std::move(cb));
}

void AlertBus::unsubscribe(std::uint64_t id) {
  // Unsubscribing from inside a callback must not deadlock: deliver_mu_ is already held by this thread then.
  bool in_dispatcher = std::this_thread::get_id() == dispatcher_id_;
  std::unique_lock deliver(deliver_mu_, std::defer_lock);
  if (!in_dispatcher) deliver.lock();
  std::lock_guard lk(sub_mu_);
  std::erase_if(subs_, [id](const std::shared_ptr<Sub>& s) {
    if (s->id != id) return false;
    s->active = false;
    return true;
  });
}

std::size_t AlertBus::dispatch_pending() {
  std::size_t n = 0;
  std::lock_guard deliver(deliver_mu_);
  auto prev_dispatcher = dispatcher_id_;
  dispatcher_id_ = std::this_thread::get_id();
  std::vector<std::shared_ptr<Sub>> targets;
  while (auto a = queue_.pop()) {
    targets.clear();
    {
      std::lock_guard lk(sub_mu_);
      for (auto& s : subs_)
        if (!s->filter || s->filter(*a)) targets.push_back(s);
    }
    // callbacks run without sub_mu_ (they may subscribe / unsubscribe); a subscriber removed meanwhile is skipped
    for (auto& s : targets) {
      if (!s->active) continue;
      try {
        s->cb(*a);
      } catch (...) {
        // a throwing subscriber must not take the dispatcher down
      }
    }
    ++n;
  }
  dispatcher_id_ = prev_dispatcher;
  return n;
}

void AlertBus::start() {
  if (running_.exchange(true)) return;
  th_ = std::thread([this] { run(); });
}

void AlertBus::stop() {
  if (!running_.exchange(false)) return;
  wake_.fetch_add(1, std::memory_order_release);
  wake_.notify_one();
  if (th_.joinable()) th_.join();
  dispatch_pending();
}

void AlertBus::run() {
  while (running_.load(std::memory_order_acquire)) {
    std::uint32_t seen = wake_.load(std::memory_order_acquire);
    dispatch_pending();
    wake_.wait(seen, std::memory_order_acquire);
  }
}

}  // namespace johnny
