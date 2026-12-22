#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>

#include "hw/serial_port.h"

#if defined(__linux__)
#include <linux/serial.h>
#elif defined(__APPLE__)
#include <IOKit/serial/ioss.h>
#endif

namespace johnny {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what + ": " + std::strerror(errno)); }

#if defined(__linux__)
speed_t linux_speed(int baud) {
  switch (baud) {
    case 115200: return B115200;
    case 230400: return B230400;
    case 460800: return B460800;
    case 500000: return B500000;
    case 921600: return B921600;
    case 1000000: return B1000000;
    default: throw std::runtime_error("unsupported baud " + std::to_string(baud));
  }
}
#endif

class PosixSerialPort final : public SerialPort {
 public:
  PosixSerialPort(const std::string& path, int baud) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd_ < 0) fail("open " + path);
    termios tio{};
    if (tcgetattr(fd_, &tio) != 0) fail("tcgetattr " + path);
    cfmakeraw(&tio);
    tio.c_cflag |= CLOCAL | CREAD;
    tio.c_cflag &= ~CRTSCTS;
    tio.c_cc[VMIN] = 0;
    tio.c_cc[VTIME] = 0;
#if defined(__linux__)
    cfsetispeed(&tio, linux_speed(baud));
    cfsetospeed(&tio, linux_speed(baud));
    if (tcsetattr(fd_, TCSANOW, &tio) != 0) fail("tcsetattr " + path);
    serial_struct ss{};  // best effort: ttyUSB drivers honour it, cdc-acm ignores it
    if (ioctl(fd_, TIOCGSERIAL, &ss) == 0) {
      ss.flags |= ASYNC_LOW_LATENCY;
      ioctl(fd_, TIOCSSERIAL, &ss);
    }
#else
    cfsetispeed(&tio, B115200);
    cfsetospeed(&tio, B115200);
    if (tcsetattr(fd_, TCSANOW, &tio) != 0) fail("tcsetattr " + path);
    speed_t speed = static_cast<speed_t>(baud);
    if (ioctl(fd_, IOSSIOSPEED, &speed) != 0) fail("IOSSIOSPEED " + path);
#endif
    tcflush(fd_, TCIOFLUSH);
  }
  ~PosixSerialPort() override {
    if (fd_ >= 0) ::close(fd_);
  }

  void write(std::span<const std::uint8_t> data) override {
    std::size_t off = 0;
    while (off < data.size()) {
      ssize_t n = ::write(fd_, data.data() + off, data.size() - off);
      if (n > 0) {
        off += static_cast<std::size_t>(n);
      } else if (n < 0 && errno != EAGAIN && errno != EINTR) {
        fail("write " + path_);
      } else {
        pollfd p{fd_, POLLOUT, 0};
        ::poll(&p, 1, 5);
      }
    }
  }

  std::size_t read(std::span<std::uint8_t> buf, Nanos deadline) override {
    for (;;) {
      ssize_t n = ::read(fd_, buf.data(), buf.size());
      if (n > 0) return static_cast<std::size_t>(n);
      if (n < 0 && errno != EAGAIN && errno != EINTR) fail("read " + path_);
      Nanos left = deadline - now_ns();
      if (left <= 0) return 0;
#if defined(__linux__)
      timespec ts{static_cast<time_t>(left / 1'000'000'000), static_cast<long>(left % 1'000'000'000)};
      pollfd p{fd_, POLLIN, 0};
      int r = ::ppoll(&p, 1, &ts, nullptr);
#else
      pollfd p{fd_, POLLIN, 0};
      int r = ::poll(&p, 1, static_cast<int>((left + 999'999) / 1'000'000));
#endif
      if (r < 0 && errno != EINTR) fail("poll " + path_);
      if (r > 0 && (p.revents & (POLLERR | POLLHUP | POLLNVAL))) throw std::runtime_error("serial port lost: " + path_);
    }
  }

  void flush_input() override { tcflush(fd_, TCIFLUSH); }

 private:
  std::string path_;
  int fd_ = -1;
};

}  // namespace

std::unique_ptr<SerialPort> open_posix_serial(const std::string& path, int baud) {
  return std::make_unique<PosixSerialPort>(path, baud);
}

}  // namespace johnny
