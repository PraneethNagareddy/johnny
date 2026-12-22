#include "goals/planner_server.h"

#include <chrono>

namespace johnny {
using nlohmann::json;

double mono_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

PlannerServer::PlannerServer(GoalManager& gm, std::string host, int port, StateJson state, std::vector<std::string> skills)
    : gm_(gm), state_(std::move(state)), skills_(std::move(skills)) {
  WsServer::Handlers h;
  h.on_text = [this](WsServer::ClientId c, const std::string& t) {
    json r = handle(t, mono_s(), c);
    if (!r.is_null()) ws_->send(c, r.dump());
  };
  h.on_close = [this](WsServer::ClientId c) {
    // the heartbeat cancels the active planner goal if no planner stays connected
    std::lock_guard lk(auth_mu_);
    authed_.erase(c);
  };
  h.on_idle = [this] { gm_.update(mono_s()); };
  ws_ = std::make_unique<WsServer>(std::move(host), port, std::move(h));
  gm_.add_sink([this](const GoalEvent& e) {
    if (e.id.rfind("planner:", 0) == 0) ws_->broadcast(e.to_json().dump());
  });
}

bool PlannerServer::start(std::string* err) { return ws_->start(err); }
void PlannerServer::stop() { ws_->stop(); }

json PlannerServer::handle(const std::string& text, double now, WsServer::ClientId client) {
  json m = json::parse(text, nullptr, false);
  if (m.is_discarded() || !m.is_object()) return {{"type", "error"}, {"error", "invalid JSON"}};
  const std::string type = m.value("type", std::string());
  if (type == "hello") {
    if (m.value("role", std::string("planner")) != "planner")
      return {{"type", "error"}, {"error", "this port is the planner endpoint (role planner)"}};
    if (!token_.empty()) {
      if (m.value("token", std::string()) != token_) return {{"type", "error"}, {"error", "bad or missing token"}};
      std::lock_guard lk(auth_mu_);
      authed_.insert(client);
    }
    gm_.heartbeat(GoalSource::Planner, now);
    return {{"type", "hello_ack"}, {"role", "planner"}, {"protocol", 1}, {"skills", skills_}};
  }
  if (type == "ping") {
    if (token_.empty() || authed_.count(client)) gm_.heartbeat(GoalSource::Planner, now);
    return {{"type", "pong"}, {"t", m.value("t", 0.0)}};
  }
  if (!token_.empty()) {
    std::lock_guard lk(auth_mu_);
    if (!authed_.count(client)) return {{"type", "error"}, {"error", "send hello with the token first"}};
  }
  gm_.heartbeat(GoalSource::Planner, now);  // any message keeps the planner alive
  if (type == "goal_submit") {
    if (!m.contains("goal") || !m["goal"].is_object()) return {{"type", "error"}, {"error", "goal_submit needs goal{}"}};
    gm_.submit(m["goal"], GoalSource::Planner, now);  // the queued / rejected event is broadcast by the sink
    return nullptr;
  }
  if (type == "goal_cancel") {
    std::string id = m.value("id", std::string());
    if (id.find(':') == std::string::npos) id = "planner:" + id;
    if (!gm_.cancel(id, now, "planner")) return {{"type", "error"}, {"error", "no such pending goal " + id}};
    return nullptr;
  }
  if (type == "goal_clear") return {{"type", "goal_cleared"}, {"n", gm_.clear(GoalSource::Planner, now)}};
  if (type == "goal_list") return gm_.list();
  if (type == "goal_get") {
    std::string id = m.value("id", std::string());
    if (id.find(':') == std::string::npos) id = "planner:" + id;
    json r = gm_.status(id);
    r["type"] = "goal";
    return r;
  }
  if (type == "state_get") {
    json s = state_ ? state_() : json::object();
    s["type"] = "state";
    return s;
  }
  if (type == "loop_stats") {
    if (!loop_stats_) return {{"type", "error"}, {"error", "loop_stats not available"}};
    return loop_stats_();
  }
  return {{"type", "error"}, {"error", "unknown message type '" + type + "'"}};
}

}  // namespace johnny
