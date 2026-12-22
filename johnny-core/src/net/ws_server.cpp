#include "net/ws_server.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <random>

namespace johnny {

// ---- SHA-1 (handshake only) ----
std::string sha1_bytes(const std::string& data) {
  std::uint32_t h[5] = {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0};
  std::string m = data;
  const std::uint64_t bits = static_cast<std::uint64_t>(data.size()) * 8;
  m.push_back(static_cast<char>(0x80));
  while (m.size() % 64 != 56) m.push_back(0);
  for (int i = 7; i >= 0; --i) m.push_back(static_cast<char>((bits >> (i * 8)) & 0xff));
  auto rol = [](std::uint32_t v, int s) { return (v << s) | (v >> (32 - s)); };
  for (std::size_t off = 0; off < m.size(); off += 64) {
    std::uint32_t w[80];
    for (int i = 0; i < 16; ++i)
      w[i] = (static_cast<std::uint32_t>(static_cast<unsigned char>(m[off + 4 * i])) << 24) |
             (static_cast<std::uint32_t>(static_cast<unsigned char>(m[off + 4 * i + 1])) << 16) |
             (static_cast<std::uint32_t>(static_cast<unsigned char>(m[off + 4 * i + 2])) << 8) |
             static_cast<std::uint32_t>(static_cast<unsigned char>(m[off + 4 * i + 3]));
    for (int i = 16; i < 80; ++i) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
    for (int i = 0; i < 80; ++i) {
      std::uint32_t f, k;
      if (i < 20) f = (b & c) | (~b & d), k = 0x5A827999;
      else if (i < 40) f = b ^ c ^ d, k = 0x6ED9EBA1;
      else if (i < 60) f = (b & c) | (b & d) | (c & d), k = 0x8F1BBCDC;
      else f = b ^ c ^ d, k = 0xCA62C1D6;
      std::uint32_t t = rol(a, 5) + f + e + k + w[i];
      e = d, d = c, c = rol(b, 30), b = a, a = t;
    }
    h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e;
  }
  std::string out;
  for (auto v : h)
    for (int i = 3; i >= 0; --i) out.push_back(static_cast<char>((v >> (i * 8)) & 0xff));
  return out;
}

std::string base64(const std::string& d) {
  static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string o;
  std::size_t i = 0;
  for (; i + 2 < d.size(); i += 3) {
    std::uint32_t v = (static_cast<unsigned char>(d[i]) << 16) | (static_cast<unsigned char>(d[i + 1]) << 8) |
                      static_cast<unsigned char>(d[i + 2]);
    o += t[(v >> 18) & 63], o += t[(v >> 12) & 63], o += t[(v >> 6) & 63], o += t[v & 63];
  }
  if (i + 1 == d.size()) {
    std::uint32_t v = static_cast<unsigned char>(d[i]) << 16;
    o += t[(v >> 18) & 63], o += t[(v >> 12) & 63], o += "==";
  } else if (i + 2 == d.size()) {
    std::uint32_t v = (static_cast<unsigned char>(d[i]) << 16) | (static_cast<unsigned char>(d[i + 1]) << 8);
    o += t[(v >> 18) & 63], o += t[(v >> 12) & 63], o += t[(v >> 6) & 63], o += '=';
  }
  return o;
}

std::string ws_accept_key(const std::string& k) { return base64(sha1_bytes(k + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11")); }

namespace {
std::string header_value(const std::string& req, const char* name) {
  std::string lower = req;
  for (auto& ch : lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  std::string key = std::string("\r\n") + name + ":";
  for (auto& ch : key) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  auto p = lower.find(key);
  if (p == std::string::npos) return {};
  p += key.size();
  auto e = req.find("\r\n", p);
  std::string v = req.substr(p, e - p);
  while (!v.empty() && v.front() == ' ') v.erase(v.begin());
  while (!v.empty() && (v.back() == ' ' || v.back() == '\r')) v.pop_back();
  return v;
}
void set_nonblock(int fd) { fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK); }
}  // namespace

std::string WsServer::frame(int opcode, const std::string& p) {
  std::string f;
  f.push_back(static_cast<char>(0x80 | opcode));
  if (p.size() < 126) {
    f.push_back(static_cast<char>(p.size()));
  } else if (p.size() < 65536) {
    f.push_back(126);
    f.push_back(static_cast<char>((p.size() >> 8) & 0xff));
    f.push_back(static_cast<char>(p.size() & 0xff));
  } else {
    f.push_back(127);
    for (int i = 7; i >= 0; --i) f.push_back(static_cast<char>((static_cast<std::uint64_t>(p.size()) >> (i * 8)) & 0xff));
  }
  return f + p;
}

WsServer::WsServer(std::string host, int port, Handlers h, int poll_ms, std::size_t max_msg)
    : host_(std::move(host)), port_(port), h_(std::move(h)), poll_ms_(poll_ms), max_msg_(max_msg) {}
WsServer::~WsServer() { stop(); }

bool WsServer::start(std::string* err) {
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<std::uint16_t>(port_));
  if (inet_pton(AF_INET, host_.c_str(), &a.sin_addr) != 1) a.sin_addr.s_addr = INADDR_ANY;
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&a), sizeof a) < 0 || ::listen(listen_fd_, 8) < 0) {
    if (err) *err = "bind/listen " + host_ + ":" + std::to_string(port_) + ": " + std::strerror(errno);
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  socklen_t len = sizeof a;
  getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&a), &len);
  port_ = ntohs(a.sin_port);
  set_nonblock(listen_fd_);
  if (pipe(wake_) == 0) set_nonblock(wake_[0]);
  running_ = true;
  th_ = std::thread([this] { run(); });
  return true;
}

void WsServer::stop() {
  if (!running_.exchange(false)) return;
  if (wake_[1] >= 0) (void)!::write(wake_[1], "x", 1);
  if (th_.joinable()) th_.join();
  for (auto& [id, c] : conns_) ::close(c.fd);
  conns_.clear();
  ::close(listen_fd_);
  ::close(wake_[0]);
  ::close(wake_[1]);
  listen_fd_ = wake_[0] = wake_[1] = -1;
}

void WsServer::send(ClientId c, const std::string& text) {
  {
    std::lock_guard lk(mu_);
    pending_.emplace_back(c, text);
  }
  if (wake_[1] >= 0) (void)!::write(wake_[1], "x", 1);
}
void WsServer::broadcast(const std::string& text) { send(-1, text); }
std::size_t WsServer::clients() const {
  std::lock_guard lk(mu_);
  std::size_t n = 0;
  for (auto& [id, c] : conns_) n += c.open;
  return n;
}

bool WsServer::handshake(Conn& c) {
  auto e = c.in.find("\r\n\r\n");
  if (e == std::string::npos) return c.in.size() < 8192;
  std::string req = c.in.substr(0, e + 4);
  c.in.erase(0, e + 4);
  std::string key = header_value(req, "Sec-WebSocket-Key");
  if (req.rfind("GET ", 0) != 0 || key.empty()) {
    c.out += "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n";
    c.closing = true;
    return true;
  }
  c.out += "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " +
           ws_accept_key(key) + "\r\n\r\n";
  c.open = true;
  return true;
}

bool WsServer::parse_frames(ClientId id, Conn& c) {
  while (c.in.size() >= 2) {
    const auto* b = reinterpret_cast<const unsigned char*>(c.in.data());
    const int op = b[0] & 0x0f;
    const bool fin = b[0] & 0x80;
    const bool masked = b[1] & 0x80;
    std::uint64_t len = b[1] & 0x7f;
    std::size_t hdr = 2;
    if (len == 126) {
      if (c.in.size() < 4) return true;
      len = (static_cast<std::uint64_t>(b[2]) << 8) | b[3];
      hdr = 4;
    } else if (len == 127) {
      if (c.in.size() < 10) return true;
      len = 0;
      for (int i = 0; i < 8; ++i) len = (len << 8) | b[2 + i];
      hdr = 10;
    }
    if (len > max_msg_) {
      c.out += frame(8, std::string("\x03\xf1", 2));  // 1009 message too big
      c.closing = true;
      return false;
    }
    if (!masked) return false;  // clients must mask
    if (c.in.size() < hdr + 4 + len) return true;
    const unsigned char* mk = b + hdr;
    std::string payload(c.in.data() + hdr + 4, len);
    for (std::size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<char>(payload[i] ^ mk[i % 4]);
    c.in.erase(0, hdr + 4 + len);
    switch (op) {
      case 0x1:
      case 0x0:  // text, or a continuation of a fragmented text message
        if (op == 0x1) c.frag.clear();
        c.frag += payload;
        if (c.frag.size() > max_msg_) {
          c.out += frame(8, std::string("\x03\xf1", 2));
          c.closing = true;
          return false;
        }
        if (fin) {
          std::string msg;
          msg.swap(c.frag);
          if (h_.on_text) h_.on_text(id, msg);
        }
        break;
      case 0x8:
        c.out += frame(8, payload.substr(0, 2));
        c.closing = true;
        return true;
      case 0x9: c.out += frame(0xA, payload); break;
      default: break;
    }
  }
  return true;
}

void WsServer::handle_read(ClientId id, Conn& c) {
  char buf[4096];
  for (;;) {
    ssize_t n = ::recv(c.fd, buf, sizeof buf, 0);
    if (n > 0) {
      c.in.append(buf, static_cast<std::size_t>(n));
      if (c.in.size() > max_msg_ + 16384) {
        c.closing = true;
        return;
      }
      continue;
    }
    if (n == 0) c.closing = true;
    else if (errno != EAGAIN && errno != EWOULDBLOCK) c.closing = true;
    break;
  }
  if (!c.open) {
    if (!handshake(c)) c.closing = true;
    if (c.open && h_.on_open) {
      // callbacks may call send(): they only touch pending_
      h_.on_open(id);
    }
  }
  if (c.open && !parse_frames(id, c)) c.closing = true;
}

void WsServer::run() {
  while (running_) {
    std::vector<pollfd> fds;
    std::vector<ClientId> ids;
    fds.push_back({listen_fd_, POLLIN, 0});
    fds.push_back({wake_[0], POLLIN, 0});
    {
      std::lock_guard lk(mu_);
      for (auto& [p, text] : pending_)
        for (auto& [id, c] : conns_)
          if (c.open && (p < 0 || p == id)) c.out += frame(1, text);
      pending_.clear();
      for (auto& [id, c] : conns_) {
        fds.push_back({c.fd, static_cast<short>(POLLIN | (c.out.empty() ? 0 : POLLOUT)), 0});
        ids.push_back(id);
      }
    }
    ::poll(fds.data(), fds.size(), poll_ms_);
    if (!running_) break;
    if (fds[1].revents & POLLIN) {
      char b[64];
      while (::read(wake_[0], b, sizeof b) > 0) {
      }
    }
    if (fds[0].revents & POLLIN) {
      for (;;) {
        int fd = ::accept(listen_fd_, nullptr, nullptr);
        if (fd < 0) break;
        set_nonblock(fd);
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
#ifdef SO_NOSIGPIPE
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
        std::lock_guard lk(mu_);
        conns_[next_++].fd = fd;
      }
    }
    std::vector<ClientId> closed;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      std::unique_lock lk(mu_);
      auto it = conns_.find(ids[i]);
      if (it == conns_.end()) continue;
      Conn& c = it->second;
      const short re = fds[i + 2].revents;
      if (re & (POLLERR | POLLHUP | POLLNVAL)) c.closing = true;
      if (re & POLLIN) {
        lk.unlock();  // handlers may call send() (takes mu_); conns_ is only mutated on this thread
        handle_read(ids[i], c);
        lk.lock();
      }
      if (!c.out.empty()) {
#ifdef MSG_NOSIGNAL
        const int fl = MSG_NOSIGNAL;
#else
        const int fl = 0;
#endif
        ssize_t n = ::send(c.fd, c.out.data(), c.out.size(), fl);
        if (n > 0) c.out.erase(0, static_cast<std::size_t>(n));
        else if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK) c.closing = true;
      }
      if (c.closing && c.out.empty()) closed.push_back(ids[i]);
      else if (c.closing && c.out.size() > 0 && (re & (POLLERR | POLLHUP))) closed.push_back(ids[i]);
    }
    for (ClientId id : closed) {
      bool was_open;
      {
        std::lock_guard lk(mu_);
        ::close(conns_[id].fd);
        was_open = conns_[id].open;
        conns_.erase(id);
      }
      if (was_open && h_.on_close) h_.on_close(id);
    }
    if (h_.on_idle) h_.on_idle();
  }
}

// ---- client ----
WsClient::~WsClient() { close(); }
void WsClient::close() {
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
}
bool WsClient::connect(const std::string& host, int port, const std::string& path) {
  addrinfo hints{}, *res = nullptr;
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0) return false;
  fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  bool ok = ::connect(fd_, res->ai_addr, res->ai_addrlen) == 0;
  freeaddrinfo(res);
  if (!ok) return false;
#ifdef SO_NOSIGPIPE
  int one = 1;
  setsockopt(fd_, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
  std::string key = base64("johnny-core-key!");
  std::string req = "GET " + path + " HTTP/1.1\r\nHost: " + host + "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n" +
                    "Sec-WebSocket-Key: " + key + "\r\nSec-WebSocket-Version: 13\r\n\r\n";
  if (::send(fd_, req.data(), req.size(), 0) != static_cast<ssize_t>(req.size())) return false;
  char b[1024];
  while (buf_.find("\r\n\r\n") == std::string::npos) {
    ssize_t n = ::recv(fd_, b, sizeof b, 0);
    if (n <= 0) return false;
    buf_.append(b, static_cast<std::size_t>(n));
  }
  auto e = buf_.find("\r\n\r\n");
  std::string resp = buf_.substr(0, e + 4);
  buf_.erase(0, e + 4);
  return resp.find(" 101 ") != std::string::npos && resp.find(ws_accept_key(key)) != std::string::npos;
}
bool WsClient::send(const std::string& t) {
  std::string f;
  f.push_back(static_cast<char>(0x81));
  if (t.size() < 126) {
    f.push_back(static_cast<char>(0x80 | t.size()));
  } else {
    f.push_back(static_cast<char>(0x80 | 126));
    f.push_back(static_cast<char>((t.size() >> 8) & 0xff));
    f.push_back(static_cast<char>(t.size() & 0xff));
  }
  const unsigned char mk[4] = {0x12, 0x34, 0x56, 0x78};
  f.append(reinterpret_cast<const char*>(mk), 4);
  for (std::size_t i = 0; i < t.size(); ++i) f.push_back(static_cast<char>(t[i] ^ mk[i % 4]));
  return ::send(fd_, f.data(), f.size(), 0) == static_cast<ssize_t>(f.size());
}
bool WsClient::send_fragmented(const std::string& t, std::size_t piece) {
  for (std::size_t off = 0; off < t.size(); off += piece) {
    const std::string part = t.substr(off, piece);
    const bool last = off + piece >= t.size();
    std::string f;
    f.push_back(static_cast<char>((last ? 0x80 : 0) | (off == 0 ? 0x1 : 0x0)));
    f.push_back(static_cast<char>(0x80 | part.size()));  // pieces < 126 bytes
    const unsigned char mk[4] = {1, 2, 3, 4};
    f.append(reinterpret_cast<const char*>(mk), 4);
    for (std::size_t i = 0; i < part.size(); ++i) f.push_back(static_cast<char>(part[i] ^ mk[i % 4]));
    if (::send(fd_, f.data(), f.size(), 0) != static_cast<ssize_t>(f.size())) return false;
  }
  return true;
}

bool WsClient::recv(std::string& text, int timeout_ms) {
  for (;;) {
    if (buf_.size() >= 2) {
      const auto* b = reinterpret_cast<const unsigned char*>(buf_.data());
      std::uint64_t len = b[1] & 0x7f;
      std::size_t hdr = 2;
      if (len == 126 && buf_.size() >= 4) len = (static_cast<std::uint64_t>(b[2]) << 8) | b[3], hdr = 4;
      else if (len == 127 && buf_.size() >= 10) {
        len = 0;
        for (int i = 0; i < 8; ++i) len = (len << 8) | b[2 + i];
        hdr = 10;
      }
      if ((b[1] & 0x7f) < 126 || hdr > 2) {
        if (buf_.size() >= hdr + len) {
          int op = b[0] & 0x0f;
          text = buf_.substr(hdr, len);
          buf_.erase(0, hdr + len);
          if (op == 1) return true;
          if (op == 8) return false;
          continue;
        }
      }
    }
    pollfd p{fd_, POLLIN, 0};
    if (::poll(&p, 1, timeout_ms) <= 0) return false;
    char b[4096];
    ssize_t n = ::recv(fd_, b, sizeof b, 0);
    if (n <= 0) return false;
    buf_.append(b, static_cast<std::size_t>(n));
  }
}

}  // namespace johnny
