#include "bus/sts_bus.h"

#include <algorithm>
#include <array>
#include <string>

namespace johnny::sts {

StsBus::StsBus(SerialPort& port, BusOptions opt) : port_(port), opt_(opt) { tx_.reserve(512); }

void StsBus::send(std::span<const std::uint8_t> pkt) {
  ++stats_.requests;
  port_.write(pkt);
}

void StsBus::drain() {
  // a late reply may still be on its way: let it arrive and throw it away so it never answers the next request
  sleep_until_ns(now_ns() + 4'000'000);
  port_.flush_input();
  parser_.clear();
}

StatusPacket StsBus::txrx(std::uint8_t id, std::uint8_t instr, std::span<const std::uint8_t> params, Nanos timeout) {
  port_.flush_input();
  parser_.clear();
  send(packet(id, instr, params));
  Nanos deadline = now_ns() + (timeout > 0 ? timeout : opt_.reply_timeout);
  std::array<std::uint8_t, 256> buf{};
  for (;;) {
    while (auto pk = parser_.pop()) {
      if (pk->id == id) {
        if (pk->error) ++stats_.servo_errors;
        return std::move(*pk);
      }
      // a stray late reply from another servo: keep waiting for ours
    }
    std::size_t n = port_.read(buf, deadline);
    if (n == 0) {
      ++stats_.timeouts;
      drain();
      throw StsError("servo " + std::to_string(id) + ": timeout");
    }
    parser_.feed(std::span(buf.data(), n));
  }
}

bool StsBus::ping(std::uint8_t id) {
  try {
    txrx(id, kPing, {}, 0);
    return true;
  } catch (const StsError&) {
    return false;
  }
}

Bytes StsBus::read(std::uint8_t id, std::uint8_t addr, std::uint8_t n) {
  std::array<std::uint8_t, 2> p{addr, n};
  auto pk = txrx(id, kRead, p, 0);
  if (pk.params.size() != n) throw StsError("servo " + std::to_string(id) + ": short read");
  return std::move(pk.params);
}

void StsBus::write(std::uint8_t id, std::uint8_t addr, std::span<const std::uint8_t> data, Nanos timeout) {
  Bytes p{addr};
  p.insert(p.end(), data.begin(), data.end());
  if (id == kBroadcast) {
    send(packet(id, kWrite, p));
    return;
  }
  txrx(id, kWrite, p, timeout);
}

int StsBus::read_reg(std::uint8_t id, std::uint8_t addr) {
  const RegInfo* r = reg_info(addr);
  if (!r) throw std::invalid_argument("unknown register " + std::to_string(addr));
  Bytes b = read(id, addr, r->size);
  std::uint32_t raw = r->size == 2 ? get_u16(b.data()) : b[0];
  return decode(raw, r->sign_bit);
}

void StsBus::write_reg(std::uint8_t id, std::uint8_t addr, int value) {
  const RegInfo* r = reg_info(addr);
  if (!r) throw std::invalid_argument("unknown register " + std::to_string(addr));
  if (!r->writable) throw std::invalid_argument(std::string("register ") + std::string(r->name) + " is read-only");
  std::uint32_t raw = encode(value, r->sign_bit);
  Bytes data{static_cast<std::uint8_t>(raw & 0xFF)};
  if (r->size == 2) data.push_back(static_cast<std::uint8_t>(raw >> 8));
  if (!r->eeprom) {
    write(id, addr, data);
    return;
  }
  const std::uint8_t unlock = 0, lock = 1;
  write(id, kRegLock, std::span(&unlock, 1));
  if (addr == kRegId) {  // the reply may come from either ID: don't wait for it
    Bytes p{addr};
    p.insert(p.end(), data.begin(), data.end());
    port_.flush_input();
    send(packet(id, kWrite, p));
    sleep_until_ns(now_ns() + 50'000'000);
    drain();
    write(static_cast<std::uint8_t>(value), kRegLock, std::span(&lock, 1));
    return;
  }
  try {
    write(id, addr, data, opt_.eeprom_reply_timeout);
  } catch (...) {
    write(id, kRegLock, std::span(&lock, 1));
    throw;
  }
  write(id, kRegLock, std::span(&lock, 1));
}

void StsBus::sync_write(std::uint8_t addr, std::uint8_t n, std::span<const std::uint8_t> ids,
                        std::span<const std::uint8_t> data) {
  if (ids.empty()) return;
  if (data.size() != ids.size() * n) throw std::invalid_argument("sync_write: data size mismatch");
  tx_.clear();
  tx_.push_back(addr);
  tx_.push_back(n);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    tx_.push_back(ids[i]);
    tx_.insert(tx_.end(), data.begin() + static_cast<long>(i * n), data.begin() + static_cast<long>((i + 1) * n));
  }
  send(packet(kBroadcast, kSyncWrite, tx_));
}

int StsBus::sync_read(std::span<const std::uint8_t> ids, std::uint8_t addr, std::uint8_t n,
                      std::span<std::uint8_t> out, std::span<bool> ok) {
  if (out.size() < ids.size() * n || ok.size() < ids.size()) throw std::invalid_argument("sync_read: buffer too small");
  std::fill(ok.begin(), ok.begin() + static_cast<long>(ids.size()), false);
  int got = 0;
  if (!opt_.use_sync_read) {
    for (std::size_t i = 0; i < ids.size(); ++i) {
      try {
        Bytes b = read(ids[i], addr, n);
        std::copy(b.begin(), b.end(), out.begin() + static_cast<long>(i * n));
        ok[i] = true;
        ++got;
      } catch (const StsError&) {
        ++stats_.missing_replies;
      }
    }
    return got;
  }
  const std::size_t chunk = static_cast<std::size_t>(std::max(1, opt_.sync_read_chunk));
  for (std::size_t k = 0; k < ids.size(); k += chunk) {
    std::size_t m = std::min(chunk, ids.size() - k);
    got += sync_read_chunk(ids.subspan(k, m), addr, n, out.subspan(k * n, m * n), ok.subspan(k, m));
  }
  return got;
}

int StsBus::sync_read_chunk(std::span<const std::uint8_t> ids, std::uint8_t addr, std::uint8_t n,
                            std::span<std::uint8_t> out, std::span<bool> ok) {
  port_.flush_input();
  parser_.clear();
  tx_.clear();
  tx_.push_back(addr);
  tx_.push_back(n);
  tx_.insert(tx_.end(), ids.begin(), ids.end());
  send(packet(kBroadcast, kSyncRead, tx_));
  Nanos deadline = now_ns() + opt_.sync_read_base_timeout + opt_.sync_read_per_reply * static_cast<Nanos>(ids.size());
  int want = static_cast<int>(ids.size()), got = 0;
  std::array<std::uint8_t, 512> buf{};
  while (got < want) {
    while (auto pk = parser_.pop()) {
      if (pk->params.size() != n) continue;  // stray late reply to another request
      for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == pk->id && !ok[i]) {
          if (pk->error) ++stats_.servo_errors;
          std::copy(pk->params.begin(), pk->params.end(), out.begin() + static_cast<long>(i * n));
          ok[i] = true;
          ++got;
          break;
        }
      }
    }
    if (got == want) break;
    std::size_t r = port_.read(buf, deadline);
    if (r == 0) break;  // a missing servo leaves a gap, not a stop: the deadline ends the wait
    parser_.feed(std::span(buf.data(), r));
  }
  stats_.missing_replies += static_cast<std::uint64_t>(want - got);
  return got;
}

std::vector<std::uint8_t> StsBus::scan(std::uint8_t first, std::uint8_t last) {
  std::vector<std::uint8_t> found;
  Nanos saved = opt_.reply_timeout;
  opt_.reply_timeout = 5'000'000;
  for (int id = first; id <= last; ++id)
    if (ping(static_cast<std::uint8_t>(id))) found.push_back(static_cast<std::uint8_t>(id));
  opt_.reply_timeout = saved;
  return found;
}

}  // namespace johnny::sts
