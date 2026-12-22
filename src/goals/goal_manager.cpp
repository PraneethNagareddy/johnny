#include "goals/goal_manager.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "skills/policy_skill.h"

namespace johnny {
using nlohmann::json;

std::string_view to_string(GoalType t) {
  switch (t) {
    case GoalType::Skill: return "skill";
    case GoalType::Velocity: return "velocity";
    case GoalType::MoveRelative: return "move_relative";
    case GoalType::Wait: return "wait";
    case GoalType::Gesture: return "gesture";
  }
  return "?";
}
std::string_view to_string(GoalSource s) {
  switch (s) {
    case GoalSource::Idle: return "idle";
    case GoalSource::Planner: return "planner";
    case GoalSource::Operator: return "operator";
    case GoalSource::EStop: return "estop";
  }
  return "?";
}
std::string_view to_string(GoalStatus s) {
  switch (s) {
    case GoalStatus::Queued: return "queued";
    case GoalStatus::Accepted: return "accepted";
    case GoalStatus::Rejected: return "rejected";
    case GoalStatus::Active: return "active";
    case GoalStatus::Succeeded: return "succeeded";
    case GoalStatus::Failed: return "failed";
    case GoalStatus::Cancelled: return "cancelled";
    case GoalStatus::Preempted: return "preempted";
  }
  return "?";
}
std::optional<GoalSource> parse_source(std::string_view s) {
  for (auto x : {GoalSource::Idle, GoalSource::Planner, GoalSource::Operator, GoalSource::EStop})
    if (to_string(x) == s) return x;
  return std::nullopt;
}
namespace {
std::optional<GoalType> parse_type(std::string_view s) {
  for (auto x : {GoalType::Skill, GoalType::Velocity, GoalType::MoveRelative, GoalType::Wait, GoalType::Gesture})
    if (to_string(x) == s) return x;
  return std::nullopt;
}
bool final_status(GoalStatus s) {
  return s == GoalStatus::Rejected || s == GoalStatus::Succeeded || s == GoalStatus::Failed ||
         s == GoalStatus::Cancelled || s == GoalStatus::Preempted;
}
double wrap(double a) {
  while (a > M_PI) a -= 2 * M_PI;
  while (a < -M_PI) a += 2 * M_PI;
  return a;
}
}  // namespace

json GoalEvent::to_json() const {
  json j{{"type", "goal_status"}, {"id", id}, {"status", to_string(status)}, {"t", t}};
  if (!reasons.empty()) j["reasons"] = reasons;
  if (status == GoalStatus::Failed && !reasons.empty()) j["reason"] = reasons.front();
  if (!skill.empty()) j["skill"] = skill;
  if (!by.empty()) j["by"] = by;
  if (progress >= 0) j["progress"] = progress;
  if (!clamped.empty()) j["clamped"] = clamped;
  return j;
}

GoalConfig GoalConfig::from_json(const json& j) {
  GoalConfig c;
  if (j.contains("allowed_types")) c.allowed_types = j["allowed_types"].get<std::vector<std::string>>();
  if (j.contains("max")) {
    c.max_vx = j["max"].value("vx", c.max_vx);
    c.max_vy = j["max"].value("vy", c.max_vy);
    c.max_yaw = j["max"].value("yaw", c.max_yaw);
  }
  c.heartbeat_s = j.value("heartbeat_s", c.heartbeat_s);
  c.operator_override_queue = j.value("operator_override", std::string("queue")) == "queue";
  c.max_queue = j.value("max_queue", c.max_queue);
  c.max_submit_per_s = j.value("max_submit_per_s", c.max_submit_per_s);
  return c;
}

GoalManager::GoalManager(GoalConfig cfg, std::vector<SkillInfo> skills, Post post, StatusFn status, StateFn state)
    : cfg_(std::move(cfg)), skills_(std::move(skills)), post_(std::move(post)), status_(std::move(status)),
      state_(std::move(state)) {}

std::vector<GoalManager::SkillInfo> GoalManager::skills_of(const SkillManager& sm) {
  std::vector<SkillInfo> v;
  for (auto& n : sm.names()) {
    const Skill* s = sm.find(n);
    v.push_back({n, s && s->result_posture().has_value()});
  }
  v.push_back({"stand", false});  // = walk with zero velocity
  return v;
}

const GoalManager::SkillInfo* GoalManager::skill_info(const std::string& n) const {
  for (auto& s : skills_)
    if (s.name == n) return &s;
  return nullptr;
}

void GoalManager::add_sink(Sink s) {
  std::lock_guard lk(mu_);
  sinks_.push_back(std::move(s));
}

void GoalManager::emit(GoalEvent e) {
  if (final_status(e.status)) final_[e.id] = e.status;
  for (auto& s : sinks_) s(e);
}

double GoalManager::clamp_param(const char* key, double v, double lo, double hi, json& clamped) const {
  double c = std::clamp(v, lo, hi);
  if (c != v) clamped[key] = {v, c};
  return c;
}

GoalEvent GoalManager::submit(const json& msg, GoalSource src, double now) {
  std::lock_guard lk(mu_);
  GoalEvent ev;
  ev.t = now;
  auto reject = [&](std::string why) {
    ev.status = GoalStatus::Rejected;
    ev.reasons.push_back(std::move(why));
    emit(ev);
    return ev;
  };
  std::string cid = msg.value("id", std::string());
  ev.id = std::string(to_string(src)) + ":" + (cid.empty() ? "g" + std::to_string(next_req_) : cid);
  if (final_.count(ev.id) || (active_ && active_->g.id == ev.id) ||
      std::any_of(queue_.begin(), queue_.end(), [&](const Goal& g) { return g.id == ev.id; }))
    return reject("duplicate goal id");
  // rate limit
  auto& sub = submits_[src];
  while (!sub.empty() && now - sub.front() > 1.0) sub.pop_front();
  if (src == GoalSource::Planner && sub.size() >= cfg_.max_submit_per_s) return reject("rate limit: too many submissions");
  sub.push_back(now);
  if (queue_.size() >= cfg_.max_queue) return reject("queue full");
  // type
  auto type = parse_type(msg.value("type", std::string()));
  if (!type) return reject("unknown goal type '" + msg.value("type", std::string()) + "'");
  if (src == GoalSource::Planner &&
      std::find(cfg_.allowed_types.begin(), cfg_.allowed_types.end(), std::string(to_string(*type))) == cfg_.allowed_types.end())
    return reject("goal type '" + std::string(to_string(*type)) + "' not allowed for the planner");
  Goal g;
  g.id = ev.id;
  g.type = *type;
  g.params = msg.value("params", json::object());
  g.priority = msg.value("priority", 0);
  g.source = src;
  g.timeout_s = msg.value("timeout_s", 0.0);
  g.after = msg.value("after", std::string());
  if (!g.after.empty() && g.after.find(':') == std::string::npos) g.after = std::string(to_string(src)) + ":" + g.after;
  std::string pre = msg.value("preempt", std::string("queue"));
  g.preempt = pre == "preempt_lower" ? Preempt::PreemptLower : pre == "reject_if_busy" ? Preempt::RejectIfBusy : Preempt::Queue;
  g.t_submit = now;
  // per-type validation + clamps
  json clamped = json::object();
  switch (g.type) {
    case GoalType::Skill:
    case GoalType::Gesture: {
      const char* key = g.type == GoalType::Gesture ? "name" : "skill";
      std::string n = g.params.value(key, std::string());
      if (n == "scoot") {  // alias: {skill: "scoot", direction: "back" | "forward"}
        std::string d = g.params.value("direction", std::string("back"));
        if (d != "back" && d != "forward") return reject("scoot direction must be back or forward");
        n = d == "back" ? "scoot_back" : "scoot_fwd";
        g.params[key] = n;
      }
      if (n.empty()) return reject(g.type == GoalType::Gesture ? "gesture needs params.name" : "skill goal needs params.skill");
      if (!skill_info(n)) return reject("unknown skill '" + n + "'");
      if (n == "estop" && src < GoalSource::Operator) return reject("estop goals only from the operator");
      if (g.timeout_s <= 0) g.timeout_s = g.type == GoalType::Gesture ? cfg_.gesture_timeout_s : cfg_.skill_timeout_s;
      if (g.params.contains("depth")) g.params["depth"] = clamp_param("depth", g.params["depth"], 0, 1, clamped);
      break;
    }
    case GoalType::Velocity: {
      if (msg.value("timeout_s", 0.0) <= 0 && src == GoalSource::Planner) return reject("velocity goals need timeout_s");
      double d = g.params.value("duration_s", 0.0);
      if (d <= 0) return reject("velocity goal needs params.duration_s > 0");
      g.params["vx"] = clamp_param("vx", g.params.value("vx", 0.0), cfg_.min_vx, cfg_.max_vx, clamped);
      g.params["vy"] = clamp_param("vy", g.params.value("vy", 0.0), -cfg_.max_vy, cfg_.max_vy, clamped);
      g.params["yaw"] = clamp_param("yaw", g.params.value("yaw", 0.0), -cfg_.max_yaw, cfg_.max_yaw, clamped);
      if (g.timeout_s <= 0) g.timeout_s = d + 10;
      if (g.timeout_s < d) g.timeout_s = d + 5;
      break;
    }
    case GoalType::MoveRelative:
      if (msg.value("timeout_s", 0.0) <= 0 && src == GoalSource::Planner) return reject("move_relative goals need timeout_s");
      if (g.timeout_s <= 0) g.timeout_s = 60;
      break;
    case GoalType::Wait: {
      double d = g.params.value("duration_s", 0.0);
      if (d <= 0 || d > cfg_.wait_max_s) return reject("wait needs 0 < duration_s <= " + std::to_string(cfg_.wait_max_s));
      g.timeout_s = d + 1;
      break;
    }
  }
  ev.clamped = clamped;
  // authority
  if (active_) {
    const Goal& a = active_->g;
    if (g.preempt == Preempt::RejectIfBusy) return reject("busy with " + a.id);
    if (src == GoalSource::Planner && a.source == GoalSource::Operator && !cfg_.operator_override_queue)
      return reject("the operator is driving");
  }
  queue_.push_back(g);
  ev.status = GoalStatus::Queued;
  emit(ev);
  // a higher source preempts a lower one (and preempt_lower preempts strictly lower)
  if (active_ && src > active_->g.source) {
    finish_active(GoalStatus::Preempted, now, {}, g.id);
  }
  return ev;
}

bool GoalManager::cancel(const std::string& id, double now, const std::string& by) {
  std::lock_guard lk(mu_);
  if (active_ && active_->g.id == id) {
    finish_active(GoalStatus::Cancelled, now, {}, by);
    return true;
  }
  for (auto it = queue_.begin(); it != queue_.end(); ++it)
    if (it->id == id) {
      GoalEvent e;
      e.id = id;
      e.status = GoalStatus::Cancelled;
      e.by = by;
      e.t = now;
      queue_.erase(it);
      emit(e);
      return true;
    }
  return false;
}

int GoalManager::clear(GoalSource src, double now) {
  std::vector<std::string> ids;
  {
    std::lock_guard lk(mu_);
    for (auto& g : queue_)
      if (g.source == src) ids.push_back(g.id);
    if (active_ && active_->g.source == src) ids.push_back(active_->g.id);
  }
  int n = 0;
  for (auto& id : ids) n += cancel(id, now, "clear");
  return n;
}

json GoalManager::list() const {
  std::lock_guard lk(mu_);
  json q = json::array();
  for (auto& g : queue_)
    q.push_back({{"id", g.id}, {"type", to_string(g.type)}, {"params", g.params}, {"priority", g.priority}});
  json a = nullptr;
  if (active_) a = {{"id", active_->g.id}, {"type", to_string(active_->g.type)}, {"params", active_->g.params}};
  return {{"type", "goal_list"}, {"queue", q}, {"active", a}};
}

json GoalManager::status(const std::string& id) const {
  std::lock_guard lk(mu_);
  if (active_ && active_->g.id == id) return {{"id", id}, {"status", "active"}};
  for (auto& g : queue_)
    if (g.id == id) return {{"id", id}, {"status", "queued"}};
  auto it = final_.find(id);
  if (it != final_.end()) return {{"id", id}, {"status", to_string(it->second)}};
  return {{"id", id}, {"status", "unknown"}};
}

void GoalManager::heartbeat(GoalSource src, double now) {
  std::lock_guard lk(mu_);
  heartbeat_[src] = now;
}

void GoalManager::stop_motion(const Active& a) {
  Command c;
  if (a.g.type == GoalType::Velocity || a.g.type == GoalType::MoveRelative) {
    c.kind = Command::Kind::Velocity;  // zero velocity: the walk stands
  } else if (a.g.type == GoalType::Skill || a.g.type == GoalType::Gesture) {
    c.kind = Command::Kind::SkillStop;
  } else {
    return;
  }
  post_(c);
}

void GoalManager::finish_active(GoalStatus st, double now, std::vector<std::string> reasons, const std::string& by) {
  if (!active_) return;
  if (st == GoalStatus::Cancelled || st == GoalStatus::Preempted || st == GoalStatus::Failed) stop_motion(*active_);
  if (st == GoalStatus::Succeeded && (active_->g.type == GoalType::Velocity || active_->g.type == GoalType::MoveRelative))
    stop_motion(*active_);
  GoalEvent e;
  e.id = active_->g.id;
  e.status = st;
  e.reasons = std::move(reasons);
  e.by = by;
  e.skill = active_->skill;
  e.t = now;
  if (st == GoalStatus::Succeeded) e.progress = 1.0;
  active_.reset();
  emit(e);
}

bool GoalManager::request_skill(Active& a, const std::string& name, const SkillParams& p) {
  std::string n = name == "stand" ? "walk" : name;
  Command c = Command::make_skill(n.c_str(), p.vx, p.vy, p.yaw, p.depth, p.side);
  c.req_id = a.req_id = next_req_++;
  a.skill = n;
  a.finished_seq = status_().finished_seq;
  a.settled_seen = false;
  post_(c);
  return true;
}

int GoalManager::poll_request(Active& a, const SkillStatus& st, double now) {
  if (st.last_req_id != a.req_id) return 0;
  auto status = static_cast<SkillManager::Status>(st.last_status);
  if (status == SkillManager::Status::Rejected) {
    finish_active(GoalStatus::Rejected, now, {std::string(st.last_text.data())});
    return -1;
  }
  return 1;
}

void GoalManager::start_next(double now) {
  if (active_ || queue_.empty()) return;
  // highest source, then priority, then FIFO; skip goals waiting for an unfinished dependency
  int best = -1;
  for (std::size_t i = 0; i < queue_.size(); ++i) {
    const Goal& g = queue_[i];
    if (!g.after.empty()) {
      auto it = final_.find(g.after);
      if (it == final_.end()) continue;  // not finished yet
    }
    if (best < 0 || g.source > queue_[best].source ||
        (g.source == queue_[best].source && g.priority > queue_[best].priority))
      best = static_cast<int>(i);
  }
  if (best < 0) return;
  Goal g = queue_[best];
  queue_.erase(queue_.begin() + best);
  if (!g.after.empty() && final_[g.after] != GoalStatus::Succeeded) {
    GoalEvent e;
    e.id = g.id;
    e.status = GoalStatus::Cancelled;
    e.reasons = {"dependency " + g.after + " " + std::string(to_string(final_[g.after]))};
    e.t = now;
    emit(e);
    return;
  }
  Active a;
  a.g = g;
  a.t_start = a.t_stage = now;
  active_ = a;
  GoalEvent e;
  e.id = g.id;
  e.status = GoalStatus::Accepted;
  e.t = now;
  emit(e);
}

void GoalManager::update(double now) {
  std::lock_guard lk(mu_);
  // planner heartbeat
  if (active_ && active_->g.source == GoalSource::Planner) {
    auto it = heartbeat_.find(GoalSource::Planner);
    double last = it == heartbeat_.end() ? active_->g.t_submit : std::max(it->second, active_->g.t_submit);
    if (now - last > cfg_.heartbeat_s) finish_active(GoalStatus::Cancelled, now, {"planner heartbeat lost"}, "heartbeat");
  }
  start_next(now);
  if (!active_) return;
  if (now - active_->t_start > active_->g.timeout_s) {
    finish_active(GoalStatus::Failed, now, {"timeout after " + std::to_string(static_cast<int>(active_->g.timeout_s)) + " s"});
    start_next(now);
    return;
  }
  step_active(now);
  if (!active_) start_next(now);
}

void GoalManager::step_active(double now) {
  Active& a = *active_;
  const SkillStatus st = status_();
  auto active_event = [&](double progress) {
    GoalEvent e;
    e.id = a.g.id;
    e.status = GoalStatus::Active;
    e.skill = a.skill;
    e.progress = progress;
    e.t = now;
    emit(e);
  };
  auto main_is = [&](const std::string& n) { return std::string(st.main.data()) == n; };
  // "ensure walking": stage 0 request walk, stage 1 wait until the walk policy runs
  auto ensure_walk = [&](int next_stage) {
    if (a.stage == 0) {
      if (main_is("walk") || main_is("run")) {
        if (st.main_settled) {
          a.stage = next_stage;
          a.t_stage = now;
          active_event(0.0);
        } else {
          a.stage = 1;
        }
        return;
      }
      request_skill(a, "walk", {});
      a.stage = 1;
      return;
    }
    if (a.stage == 1) {
      if (a.req_id && poll_request(a, st, now) < 0) return;
      if ((main_is("walk") || main_is("run")) && st.main_settled) {
        a.stage = next_stage;
        a.t_stage = now;
        active_event(0.0);
      }
    }
  };
  auto send_vel = [&](double vx, double vy, double yaw) {
    if (a.last_vel_t >= 0 && now - a.last_vel_t < 0.1 && vx == a.vx && vy == a.vy && yaw == a.yaw) return;
    Command c;
    c.kind = Command::Kind::Velocity;
    c.vx = vx;
    c.vy = vy;
    c.yaw = yaw;
    post_(c);
    a.vx = vx, a.vy = vy, a.yaw = yaw, a.last_vel_t = now;
  };

  switch (a.g.type) {
    case GoalType::Skill:
    case GoalType::Gesture: {
      const std::string name = a.g.params.value(a.g.type == GoalType::Gesture ? "name" : "skill", std::string());
      const SkillInfo* info = skill_info(name);
      if (a.stage == 0) {
        SkillParams p;
        p.vx = a.g.params.value("vx", 0.0);
        p.vy = a.g.params.value("vy", 0.0);
        p.yaw = a.g.params.value("yaw", 0.0);
        p.depth = a.g.params.value("depth", 0.0);
        std::string side = a.g.params.value("side", std::string());
        p.side = side == "left" ? 1 : side == "right" ? -1 : 0;
        request_skill(a, name, p);
        a.stage = 1;
        return;
      }
      int r = poll_request(a, st, now);
      if (r <= 0) return;
      if (a.stage == 1) {
        a.stage = 2;
        active_event(0.0);
      }
      if (info && info->transition) {
        if (st.finished_seq != a.finished_seq && std::string(st.finished.data()) == a.skill) {
          if (st.finished_ok) finish_active(GoalStatus::Succeeded, now);
          else finish_active(GoalStatus::Failed, now, {a.skill + " failed: " + std::string(st.finished_reason.data())});
        }
        return;
      }
      if (main_is(a.skill) && st.main_settled) {
        finish_active(GoalStatus::Succeeded, now);
        return;
      }
      if (main_is(a.skill)) a.settled_seen = true;
      if (a.settled_seen && !main_is(a.skill) && !st.busy)
        finish_active(GoalStatus::Failed, now, {"interrupted: " + std::string(st.active.data()) + " active"});
      return;
    }
    case GoalType::Velocity: {
      if (a.stage < 2) {
        ensure_walk(2);
        return;
      }
      if (!main_is("walk") && !main_is("run")) {
        finish_active(GoalStatus::Failed, now, {"walking stopped: " + std::string(st.active.data()) + " active"});
        return;
      }
      const double d = a.g.params.value("duration_s", 0.0);
      const double el = now - a.t_stage;
      if (el >= d) {
        finish_active(GoalStatus::Succeeded, now);
        return;
      }
      send_vel(a.g.params.value("vx", 0.0), a.g.params.value("vy", 0.0), a.g.params.value("yaw", 0.0));
      return;
    }
    case GoalType::MoveRelative: {
      if (a.stage < 2) {
        ensure_walk(2);
        if (a.stage == 2) {
          // plan the translation (timed, v1) at move_speed / max_vy; the turn is closed loop on the IMU yaw
          const double dx = a.g.params.value("dx", 0.0), dy = a.g.params.value("dy", 0.0);
          const double tx = std::abs(dx) / cfg_.move_speed, ty = std::abs(dy) / cfg_.max_vy;
          a.dur = std::max(tx, ty);
          if (a.dur > 0) {
            a.vx = 0, a.vy = 0, a.yaw = 0, a.last_vel_t = -1;
            a.g.params["_vx"] = std::clamp(dx / a.dur, cfg_.min_vx, cfg_.max_vx);
            a.g.params["_vy"] = std::clamp(dy / a.dur, -cfg_.max_vy, cfg_.max_vy);
          }
        }
        return;
      }
      if (!main_is("walk") && !main_is("run")) {
        finish_active(GoalStatus::Failed, now, {"walking stopped: " + std::string(st.active.data()) + " active"});
        return;
      }
      const double dyaw = a.g.params.value("dyaw", 0.0);
      if (a.stage == 2) {  // translate
        const double el = now - a.t_stage;
        if (el < a.dur) {
          send_vel(a.g.params.value("_vx", 0.0), a.g.params.value("_vy", 0.0), 0.0);
          return;
        }
        a.stage = 3;
        a.yaw0 = state_().imu.yaw;
        a.t_stage = now;
      }
      // turn (closed loop on yaw)
      const double err = wrap(a.yaw0 + dyaw - state_().imu.yaw);
      if (std::abs(err) < cfg_.turn_tol_rad) {
        finish_active(GoalStatus::Succeeded, now);
        return;
      }
      double rate = std::clamp(cfg_.turn_kp * err, -cfg_.max_yaw, cfg_.max_yaw);
      if (std::abs(rate) < cfg_.turn_min_rate) rate = std::copysign(cfg_.turn_min_rate, err);
      send_vel(0, 0, rate);
      return;
    }
    case GoalType::Wait: {
      if (a.stage == 0) {
        a.stage = 2;
        active_event(0.0);
      }
      if (now - a.t_start >= a.g.params.value("duration_s", 0.0)) finish_active(GoalStatus::Succeeded, now);
      return;
    }
  }
}

}  // namespace johnny
