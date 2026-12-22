#include "hw/i2c.h"

#include <stdexcept>
#include <string>

#if defined(__linux__)
#include <fcntl.h>
#include <linux/i2c-dev.h>
#include <linux/i2c.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#endif

namespace johnny {

#if defined(__linux__)
namespace {
class LinuxI2c final : public I2cDevice {
 public:
  LinuxI2c(int bus, int address) : addr_(static_cast<std::uint16_t>(address)) {
    std::string path = "/dev/i2c-" + std::to_string(bus);
    fd_ = ::open(path.c_str(), O_RDWR);
    if (fd_ < 0) throw std::runtime_error("open " + path + ": " + std::strerror(errno));
  }
  ~LinuxI2c() override { ::close(fd_); }

  void write(std::span<const std::uint8_t> data) override {
    i2c_msg m{addr_, 0, static_cast<std::uint16_t>(data.size()), const_cast<std::uint8_t*>(data.data())};
    i2c_rdwr_ioctl_data x{&m, 1};
    if (ioctl(fd_, I2C_RDWR, &x) < 0) throw std::runtime_error(std::string("i2c write: ") + std::strerror(errno));
  }
  void write_read(std::span<const std::uint8_t> w, std::span<std::uint8_t> r) override {
    i2c_msg m[2]{{addr_, 0, static_cast<std::uint16_t>(w.size()), const_cast<std::uint8_t*>(w.data())},
                 {addr_, I2C_M_RD, static_cast<std::uint16_t>(r.size()), r.data()}};
    i2c_rdwr_ioctl_data x{m, 2};
    if (ioctl(fd_, I2C_RDWR, &x) < 0) throw std::runtime_error(std::string("i2c read: ") + std::strerror(errno));
  }

 private:
  int fd_ = -1;
  std::uint16_t addr_;
};
}  // namespace

std::unique_ptr<I2cDevice> open_i2c(int bus, int address) { return std::make_unique<LinuxI2c>(bus, address); }
#else
std::unique_ptr<I2cDevice> open_i2c(int, int) { throw std::runtime_error("I2C is only available on Linux (use --mock)"); }
#endif

}  // namespace johnny
