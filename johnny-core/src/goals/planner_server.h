#pragma once
// Planner WebSocket endpoint (default :8766), ARCHITECTURE.md §10b. Every client on this port is the Planner
// source. Messages (JSON text frames):
//   in : hello{role:"planner"} | ping{t} (= heartbeat) | goal_submit{goal} | goal_cancel{id} | goal_clear |
//        goal_list | goal_get{id} | state_get | loop_stats
//   out: hello_ack{port, skills} | pong{t} | goal_status{...} (broadcast) | goal_list | goal{id,status} |
//        state{posture, battery, faults, skill, ...} | error{error}
// The GoalManager's update() runs on this server's thread (on_idle, ~50 Hz).
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>

#include "goals/goal_manager.h"
#include "net/ws_server.h"

namespace johnny {

class PlannerServer {
 public:
  using StateJson = std::function<nlohmann::json()>;
  PlannerServer(GoalManager& gm, std::string host, int port, StateJson state, std::vector<std::string> skills);
  void set_loop_stats(StateJson f) { loop_stats_ = std::move(f); }  ///< answers {"type": "loop_stats"}
  /// Shared secret: when set, a client must send hello{role:"planner", token} before anything but hello / ping.
  void set_token(std::string t) { token_ = std::move(t); }
  bool start(std::string* err = nullptr);
  void stop();
  int port() const { return ws_->port(); }
  std::size_t clients() const { return ws_->clients(); }
  /// Handle one message (unit-testable without sockets); returns the direct reply (may be null).
  nlohmann::json handle(const std::string& text, double now, WsServer::ClientId client = 0);

 private:
  GoalManager& gm_;
  StateJson state_, loop_stats_;
  std::string token_;
  std::mutex auth_mu_;
  std::set<WsServer::ClientId> authed_;
  std::vector<std::string> skills_;
  std::unique_ptr<WsServer> ws_;
};

double mono_s();  ///< monotonic seconds (the GoalManager clock)

}  // namespace johnny
