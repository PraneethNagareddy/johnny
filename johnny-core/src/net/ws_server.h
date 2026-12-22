#pragma once
// Minimal dependency-free WebSocket server (RFC 6455): one thread, poll(), text frames, ping/pong, close.
// For the planner (:8766) and later the Studio protocol v2. Not for the RT thread. Bound to a host (default
// 0.0.0.0: the planner runs on the LAN); messages over max_msg are refused (close 1009).
#include <atomic>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace johnny {

std::string sha1_bytes(const std::string& data);
std::string base64(const std::string& data);
std::string ws_accept_key(const std::string& client_key);

class WsServer {
 public:
  using ClientId = int;
  struct Handlers {
    std::function<void(ClientId)> on_open;
    std::function<void(ClientId, const std::string&)> on_text;
    std::function<void(ClientId)> on_close;
    std::function<void()> on_idle;  ///< called each poll cycle (~ every poll_ms)
  };
  WsServer(std::string host, int port, Handlers h, int poll_ms = 20, std::size_t max_msg = 64 * 1024);
  ~WsServer();
  bool start(std::string* err = nullptr);  ///< bind + listen, spawn the thread
  void stop();
  int port() const { return port_; }  ///< the bound port (if 0 was given)
  /// Thread-safe: queued and flushed by the server thread.
  void send(ClientId c, const std::string& text);
  void broadcast(const std::string& text);
  std::size_t clients() const;

 private:
  struct Conn {
    int fd = -1;
    bool open = false;  ///< handshake done
    std::string in, out;
    std::string frag;  ///< a fragmented text message being assembled (until FIN)
    bool closing = false;
  };
  void run();
  void handle_read(ClientId id, Conn& c);
  bool handshake(Conn& c);
  bool parse_frames(ClientId id, Conn& c);
  static std::string frame(int opcode, const std::string& payload);

  std::string host_;
  int port_;
  Handlers h_;
  int poll_ms_;
  std::size_t max_msg_;
  int listen_fd_ = -1;
  int wake_[2] = {-1, -1};
  std::atomic<bool> running_{false};
  std::thread th_;
  mutable std::mutex mu_;  ///< conns_ out buffers + pending sends
  std::map<ClientId, Conn> conns_;
  std::vector<std::pair<ClientId, std::string>> pending_;  ///< -1 = broadcast
  ClientId next_ = 1;
};

/// A blocking test/CLI client (handshake + text frames). Returns false on error.
class WsClient {
 public:
  ~WsClient();
  bool connect(const std::string& host, int port, const std::string& path = "/");
  bool send(const std::string& text);
  bool send_fragmented(const std::string& text, std::size_t piece);  ///< tests: text + continuation frames
  bool recv(std::string& text, int timeout_ms);
  void close();

 private:
  int fd_ = -1;
  std::string buf_;
};

}  // namespace johnny
