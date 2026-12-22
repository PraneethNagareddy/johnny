#pragma once
// Imu facade: the ICM-45686 (or a mock) read in its own thread at imu_hz, rotated from the chip mount into
// base_link, gyro bias removed, fused by a Mahony estimator. Gyro and Accelerometer are views of it.
#include <atomic>
#include <memory>
#include <thread>

#include "core/seqlock.h"
#include "sensors/imu.h"
#include "sensors/mahony.h"

namespace johnny {

struct ImuState {
  Nanos t = 0;            ///< sample time
  bool ok = false;
  Quat quat{1, 0, 0, 0};  ///< q_WB
  Vec3 gravity_b{0, 0, -1};
  Vec3 gyro_b{0, 0, 0};   ///< rad/s, base frame, bias removed
  Vec3 accel_b{0, 0, 0};  ///< m/s^2, base frame
  double yaw = 0;         ///< heading of fwd_b (drifts slowly)
  double temp_c = 0;
  std::uint64_t samples = 0, errors = 0;
};

class Imu;

/// Angular rate in base_link, bias removed.
class Gyro {
 public:
  explicit Gyro(Imu& imu) : imu_(imu) {}
  Vec3 rate() const;
  Vec3 bias() const;
  /// Average for `seconds` while still and store as bias (also aligns the estimator to gravity).
  Vec3 calibrate(double seconds);

 private:
  Imu& imu_;
};

/// Specific force in base_link (m/s^2; +z up at rest).
class Accelerometer {
 public:
  explicit Accelerometer(Imu& imu) : imu_(imu) {}
  Vec3 specificForce() const;

 private:
  Imu& imu_;
};

class Imu {
 public:
  struct Options {
    double hz = 400;
    Vec3 mount_rpy_deg{0, 0, 0};  ///< rotation of the chip frame relative to base_link (v_B = R v_S)
    Vec3 fwd_b{0, -1, 0};         ///< base_link forward axis (johnny_e1: ~ -y)
    Mahony::Params mahony{};
    int rt_priority = 70;
    int cpu = 2;
  };
  Imu(std::unique_ptr<ImuDevice> dev, Options opt);
  ~Imu();
  Imu(const Imu&) = delete;
  Imu& operator=(const Imu&) = delete;

  Gyro& gyro() { return gyro_; }
  Accelerometer& accelerometer() { return accel_; }

  Vec3 calibrate(double seconds);  ///< see Gyro::calibrate; call before start()
  void start();
  void stop();
  /// Latest state (lock-free; safe from the RT thread).
  ImuState state() const;
  Vec3 bias() const { return bias_; }

  /// One raw sample through the pipeline, on the calling thread (tests; threadless use).
  void process(const ImuRaw& raw, double dt);

 private:
  void run();
  std::unique_ptr<ImuDevice> dev_;
  Options opt_;
  Mat3 r_bs_;
  Vec3 bias_{0, 0, 0};
  Mahony filt_;
  ImuState work_;
  Seqlock<ImuState> out_;
  std::atomic<bool> running_{false};
  std::thread th_;
  Gyro gyro_{*this};
  Accelerometer accel_{*this};
};

}  // namespace johnny
