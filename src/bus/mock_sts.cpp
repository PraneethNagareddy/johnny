#include "bus/mock_sts.h"

#include <algorithm>
#include <cmath>

namespace johnny::sts {
namespace {
void put16(std::array<std::uint8_t, 256>& m, int a, std::uint32_t v) {
  m[a] = static_cast<std::uint8_t>(v & 0xFF);
  m[a + 1] = static_cast<std::uint8_t>((v >> 8) & 0xFF);
}
std::uint16_t get16(const std::array<std::uint8_t, 256>& m, int a) { return static_cast<std::uint16_t>(m[a] | (m[a + 1] << 8)); }
}  // namespace

MockServo::MockServo(std::uint8_t id, double start_ticks) : pos(start_ticks) {
  mem[0] = 3; mem[1] = 10; mem[3] = 9; mem[4] = 3;
  mem[5] = id; mem[6] = 0; mem[7] = 0; mem[8] = 1;
  put16(mem, 11, 4095);
  mem[13] = 70; mem[14] = 140; mem[15] = 40;
  put16(mem, 16, 1000);
  mem[21] = 32; mem[22] = 32; mem[23] = 0;
  put16(mem, 48, 1000);
  mem[55] = 1;
  put16(mem, 42, static_cast<std::uint32_t>(std::lround(pos)));
  step(0.0);
}

void MockServo::step(double dt) {
  int goal = decode(get16(mem, 42), 15);
  bool torque = mem[40] == 1;
  double vmax = get16(mem, 46) ? get16(mem, 46) : 3060.0;  // ~4.7 rad/s no-load
  bool speed_limited = false;
  if (torque) {
    double err = goal - pos;
    speed_limited = std::abs(err * 12.0) > vmax;
    vel = std::clamp(err * 12.0, -vmax, vmax);
    pos += vel * dt;
  } else {
    vel = 0.0;
  }
  // load ~ PWM duty: proportional to the position error and capped at 25 % (the servo follows its speed profile, so
  // free motion never reads as a stall). Stalls and contacts in tests come from external_load.
  (void)speed_limited;
  double load = torque ? std::clamp((goal - pos) * 4.0, -250.0, 250.0) : 0.0;
  load += external_load;
  temp += dt * (std::abs(load) / 1000.0 * 0.8 - (temp - 30.0) * 0.01);
  double cur = std::abs(load) * 0.25 + (torque ? 8.0 : 2.0);
  int p = static_cast<int>(std::lround(pos)) % 4096;
  if (p < 0) p += 4096;
  put16(mem, 56, encode(p, 15));
  put16(mem, 58, encode(static_cast<int>(vel), 15));
  put16(mem, 60, encode(static_cast<int>(load), 10));
  mem[62] = 120;
  mem[63] = static_cast<std::uint8_t>(temp);
  mem[65] = 0;
  mem[66] = std::abs(vel) > 5 ? 1 : 0;
  put16(mem, 69, encode(static_cast<int>(cur), 15));
}

void MockServo::write(std::uint8_t addr, std::span<const std::uint8_t> data) {
  if (addr == 40 && !data.empty() && data[0] == 128) {  // calibration: present position becomes 2048
    int off = decode(get16(mem, 31), 11) + static_cast<int>(pos) - 2048;
    put16(mem, 31, encode(off, 11));
    pos = 2048.0;
    put16(mem, 42, 2048);
    return;
  }
  if (addr < 40 && mem[55] == 1 && addr != 55) return;  // EEPROM locked: silently ignored like the real servo
  for (std::size_t i = 0; i < data.size() && addr + i < mem.size(); ++i) mem[addr + i] = data[i];
}

MockStsPort::MockStsPort(const std::set<std::uint8_t>& ids) : MockStsPort(ids, Options{}) {}

MockStsPort::MockStsPort(const std::set<std::uint8_t>& ids, Options opt) : opt_(opt) {
  for (auto id : ids) servos_.emplace(id, MockServo(id, 2048.0 + ((id * 37) % 81) - 40));
  t_last_ = now_ns();
}

MockServo* MockStsPort::servo(std::uint8_t id) {
  std::lock_guard lk(mu_);
  auto it = servos_.find(id);
  return it == servos_.end() ? nullptr : &it->second;
}

void MockStsPort::set_silent(std::uint8_t id, bool silent) {
  std::lock_guard lk(mu_);
  if (silent) silent_.insert(id); else silent_.erase(id);
}

void MockStsPort::inject_late_bytes(std::span<const std::uint8_t> b) {
  std::lock_guard lk(mu_);
  late_.insert(late_.end(), b.begin(), b.end());
}

void MockStsPort::advance_motion() {
  Nanos now = now_ns();
  double dt = std::min(ns_to_s(now - t_last_), 2.0);
  t_last_ = now;
  // integrate in small substeps so a long idle gap is not one huge (unstable) step
  constexpr double kSub = 0.002;
  int n = std::max(1, static_cast<int>(std::ceil(dt / kSub)));
  for (auto& [id, s] : servos_)
    for (int i = 0; i < n; ++i) s.step(dt / n);
}

void MockStsPort::reply(std::uint8_t id, std::span<const std::uint8_t> params) {
  if (silent_.count(id)) return;
  Bytes body{id, static_cast<std::uint8_t>(params.size() + 2), 0};
  body.insert(body.end(), params.begin(), params.end());
  Bytes pk{0xFF, 0xFF};
  pk.insert(pk.end(), body.begin(), body.end());
  pk.push_back(checksum(body));
  const Nanos byte_ns = opt_.model_wire_time ? static_cast<Nanos>(10.0 / opt_.baud * 1e9) : 0;
  for (auto b : pk) {
    wire_free_ += byte_ns;
    rx_.push_back({wire_free_, b});
  }
}

void MockStsPort::write(std::span<const std::uint8_t> pkt) {
  std::lock_guard lk(mu_);
  ++writes_;
  Nanos now = now_ns();
  const Nanos byte_ns = opt_.model_wire_time ? static_cast<Nanos>(10.0 / opt_.baud * 1e9) : 0;
  wire_free_ = std::max(wire_free_, now) + byte_ns * static_cast<Nanos>(pkt.size()) +
               (opt_.model_wire_time ? opt_.turnaround : 0);
  for (auto b : late_) rx_.push_back({now, b});
  late_.clear();
  if (pkt.size() < 6 || pkt[0] != 0xFF || pkt[1] != 0xFF) return;
  std::uint8_t id = pkt[2], len = pkt[3], instr = pkt[4];
  if (pkt.size() < static_cast<std::size_t>(4 + len)) return;
  if (checksum(pkt.subspan(2, len + 1)) != pkt[3 + len]) return;
  std::span<const std::uint8_t> p = pkt.subspan(5, len - 2);
  advance_motion();
  auto it = servos_.find(id);
  bool have = it != servos_.end();
  switch (instr) {
    case kPing:
      if (have) reply(id, {});
      break;
    case kRead:
      if (have && p.size() == 2) reply(id, std::span(it->second.mem).subspan(p[0], p[1]));
      break;
    case kWrite:
      if (have && !p.empty()) {
        it->second.write(p[0], p.subspan(1));
        std::uint8_t now_id = it->second.mem[5];
        if (now_id != id) {  // ID changed: the servo re-addresses
          auto node = servos_.extract(it);
          node.key() = now_id;
          servos_.insert(std::move(node));
        }
        reply(now_id, {});
      }
      break;
    case kSyncRead:
      if (p.size() >= 2)
        for (std::size_t i = 2; i < p.size(); ++i)
          if (auto s = servos_.find(p[i]); s != servos_.end())
            reply(p[i], std::span(s->second.mem).subspan(p[0], p[1]));
      break;
    case kSyncWrite:
      if (p.size() >= 2) {
        std::size_t n = p[1];
        for (std::size_t k = 2; k + 1 + n <= p.size(); k += n + 1)
          if (auto s = servos_.find(p[k]); s != servos_.end()) s->second.write(p[0], p.subspan(k + 1, n));
      }
      break;
    default:
      break;
  }
}

std::size_t MockStsPort::read(std::span<std::uint8_t> buf, Nanos deadline) {
  std::unique_lock lk(mu_);
  for (;;) {
    Nanos now = now_ns();
    std::size_t n = 0;
    while (n < buf.size() && n < rx_.size() && rx_[n].at <= now) {
      buf[n] = rx_[n].byte;
      ++n;
    }
    if (n > 0) {
      rx_.erase(rx_.begin(), rx_.begin() + static_cast<long>(n));
      return n;
    }
    if (now >= deadline) return 0;
    Nanos next = rx_.empty() ? deadline : std::min(deadline, rx_.front().at);
    lk.unlock();
    sleep_until_ns(std::min(next, now + 200'000));
    lk.lock();
  }
}

void MockStsPort::flush_input() {
  std::lock_guard lk(mu_);
  Nanos now = now_ns();
  std::erase_if(rx_, [now](const Pending& p) { return p.at <= now; });
}

}  // namespace johnny::sts
