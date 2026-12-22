#include "robot/imu.h"

#include <numbers>

#include "core/rt.h"

namespace johnny {
namespace {
double d2r(double d) { return d * std::numbers::pi / 180.0; }
}

Vec3 Gyro::rate() const { return imu_.state().gyro_b; }
Vec3 Gyro::bias() const { return imu_.bias(); }
Vec3 Gyro::calibrate(double seconds) { return imu_.calibrate(seconds); }
Vec3 Accelerometer::specificForce() const { return imu_.state().accel_b; }

Imu::Imu(std::unique_ptr<ImuDevice> dev, Options opt)
    : dev_(std::move(dev)), opt_(opt),
      r_bs_(rpy_to_mat(d2r(opt.mount_rpy_deg[0]), d2r(opt.mount_rpy_deg[1]), d2r(opt.mount_rpy_deg[2]))),
      filt_(opt.mahony) {}

Imu::~Imu() { stop(); }

void Imu::process(const ImuRaw& raw, double dt) {
  Vec3 a = r_bs_ * raw.accel, g = r_bs_ * raw.gyro;
  for (int k = 0; k < 3; ++k) g[k] -= bias_[k];
  filt_.update(g, a, dt);
  work_.t = raw.t;
  work_.ok = true;
  work_.quat = filt_.quat();
  work_.gravity_b = filt_.gravity_base();
  work_.gyro_b = g;
  work_.accel_b = a;
  work_.yaw = filt_.yaw(opt_.fwd_b);
  work_.temp_c = raw.temp_c;
  ++work_.samples;
  out_.store(work_);
}

Vec3 Imu::calibrate(double seconds) {
  const Nanos period = s_to_ns(1.0 / opt_.hz);
  Vec3 gs{0, 0, 0}, as{0, 0, 0};
  int n = 0;
  Nanos end = now_ns() + s_to_ns(seconds), next = now_ns();
  while (now_ns() < end) {
    ImuRaw r;
    if (dev_->read(r)) {
      Vec3 a = r_bs_ * r.accel, g = r_bs_ * r.gyro;
      for (int k = 0; k < 3; ++k) {
        gs[k] += g[k];
        as[k] += a[k];
      }
      ++n;
    }
    next += period;
    sleep_until_ns(next);
  }
  if (n > 0) {
    for (int k = 0; k < 3; ++k) {
      bias_[k] = gs[k] / n;
      as[k] /= n;
    }
    filt_.reset_from_accel(as);
    work_.gravity_b = filt_.gravity_base();
    work_.quat = filt_.quat();
    out_.store(work_);
  }
  return bias_;
}

void Imu::start() {
  if (running_.exchange(true)) return;
  th_ = std::thread([this] { run(); });
}

void Imu::stop() {
  if (!running_.exchange(false)) return;
  if (th_.joinable()) th_.join();
}

ImuState Imu::state() const { return out_.load(); }

void Imu::run() {
  setup_realtime_thread(opt_.rt_priority, opt_.cpu);
  const Nanos period = s_to_ns(1.0 / opt_.hz);
  Nanos next = now_ns(), last_t = 0;
  while (running_) {
    ImuRaw raw;
    if (dev_->read(raw)) {
      double dt = last_t ? ns_to_s(raw.t - last_t) : 1.0 / opt_.hz;
      if (dt <= 0 || dt > 0.05) dt = 1.0 / opt_.hz;
      last_t = raw.t;
      process(raw, dt);
    } else {
      ++work_.errors;
      work_.ok = false;
      out_.store(work_);
    }
    next += period;
    Nanos now = now_ns();
    if (next < now) next = now;  // fell behind: don't burst
    sleep_until_ns(next);
  }
}

}  // namespace johnny
