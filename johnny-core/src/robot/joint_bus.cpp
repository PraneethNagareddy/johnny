#include "robot/joint_bus.h"

namespace johnny {
namespace {
constexpr std::uint8_t kFastAddr = sts::kRegPresentPosition, kFastLen = 4;  // 56..59
constexpr std::uint8_t kSlowAddr = sts::kRegPresentLoad, kSlowLen = 11;     // 60..70
constexpr Nanos kRetryPeriod = 1'000'000'000;
}  // namespace

JointBus::JointBus(sts::StsBus& bus, const JointArray& joints, double dt_nominal)
    : bus_(bus), joints_(joints), dt_(dt_nominal), ok_(new bool[kNumJoints]) {
  for (int j = 0; j < kNumJoints; ++j)
    if (joints_[j] && joints_[j]->enabled()) enabled_.push_back(j);
  ids_.reserve(kNumJoints);
  buf_.resize(kNumJoints * 16);
  wbuf_.resize(kNumJoints * 2);
}

int JointBus::readFast() {
  Nanos now = now_ns();
  ids_.clear();
  for (int j : enabled_) {
    Servo& s = joints_[j]->servo();
    if (s.misses() >= Servo::kMissLimit && now - last_try_[j] < kRetryPeriod) continue;
    last_try_[j] = now;
    which_[ids_.size()] = j;
    ids_.push_back(static_cast<std::uint8_t>(s.id()));
  }
  bus_.sync_read(ids_, kFastAddr, kFastLen, buf_, std::span(ok_.get(), ids_.size()));
  t_read_ = now_ns();
  int fresh = 0;
  for (std::size_t k = 0; k < ids_.size(); ++k) {
    Joint& jt = *joints_[which_[k]];
    if (!ok_[k]) {
      jt.onMissedRead();
      continue;
    }
    const std::uint8_t* p = buf_.data() + k * kFastLen;
    jt.servo().applyFast(sts::decode(sts::get_u16(p), 15), sts::decode(sts::get_u16(p + 2), 15), t_read_);
    jt.onFastRead(dt_);
    ++fresh;
  }
  return fresh;
}

int JointBus::readSlow(int count) {
  if (enabled_.empty()) return 0;
  ids_.clear();
  for (int c = 0; c < count && c < static_cast<int>(enabled_.size()); ++c) {
    int j = enabled_[slow_cursor_++ % enabled_.size()];
    if (!joints_[j]->servo().online()) continue;
    which_[ids_.size()] = j;
    ids_.push_back(static_cast<std::uint8_t>(joints_[j]->servo().id()));
  }
  int got = bus_.sync_read(ids_, kSlowAddr, kSlowLen, buf_, std::span(ok_.get(), ids_.size()));
  for (std::size_t k = 0; k < ids_.size(); ++k)
    if (ok_[k]) joints_[which_[k]]->servo().applySlow(buf_.data() + k * kSlowLen);
  return got;
}

void JointBus::collect_ids(const JointMask& mask) {
  ids_.clear();
  for (int j : enabled_)
    if (mask[j]) {
      which_[ids_.size()] = j;
      ids_.push_back(static_cast<std::uint8_t>(joints_[j]->servo().id()));
    }
}

void JointBus::writeTargets(const JointMask& mask) {
  collect_ids(mask);
  for (std::size_t k = 0; k < ids_.size(); ++k) {
    std::uint32_t t = sts::encode(joints_[which_[k]]->targetTicks(), 15);
    wbuf_[2 * k] = static_cast<std::uint8_t>(t & 0xFF);
    wbuf_[2 * k + 1] = static_cast<std::uint8_t>(t >> 8);
  }
  bus_.sync_write(sts::kRegGoalPosition, 2, ids_, std::span(wbuf_.data(), 2 * ids_.size()));
}

void JointBus::setTorque(bool on, const JointMask& mask) {
  collect_ids(mask);
  std::fill(wbuf_.begin(), wbuf_.begin() + static_cast<long>(ids_.size()), on ? 1 : 0);
  bus_.sync_write(sts::kRegTorqueEnable, 1, ids_, std::span(wbuf_.data(), ids_.size()));
  for (std::size_t k = 0; k < ids_.size(); ++k) joints_[which_[k]]->servo().noteTorque(on);
}

void JointBus::prepareForControl() {
  collect_ids(all_joints());
  std::fill(wbuf_.begin(), wbuf_.end(), 0);
  bus_.sync_write(sts::kRegAcceleration, 1, ids_, std::span(wbuf_.data(), ids_.size()));
  bus_.sync_write(sts::kRegGoalSpeed, 2, ids_, std::span(wbuf_.data(), 2 * ids_.size()));
}

}  // namespace johnny
