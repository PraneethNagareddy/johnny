#include "skills/skill_manager.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <nlohmann/json.hpp>
#include <queue>

#include "robot/robot.h"

namespace johnny {

std::string SkillManager::Result::str() const {
  std::string s = status == Status::Accepted ? "accepted" : status == Status::Queued ? "queued" : "rejected";
  if (!chain.empty()) {
    s += " [";
    for (std::size_t i = 0; i < chain.size(); ++i) s += (i ? " -> " : "") + chain[i];
    s += "]";
  }
  if (why.n) s += ": " + why.str();
  if (clamped) s += " (params clamped to the trained range)";
  return s;
}

SkillManager::SkillManager(Robot& robot) : robot_(robot) {
  ctx_.robot = &robot;
  hold_ = static_cast<HoldSkill*>(&add(std::make_unique<HoldSkill>()));
  add(std::make_unique<RelaxSkill>());
  add(std::make_unique<EStopSkill>());
  AlertBus& ab = robot.alerts();
  sub_fell_ = ab.subscribe(AlertType::FellDown, [this](const Alert&) { events_.fetch_or(kEvFell); });
  sub_batt_ = ab.subscribe(AlertType::CriticalBattery, [this](const Alert&) { events_.fetch_or(kEvCritical); });
  sub_fault_ = ab.subscribe(AlertType::ServoFault, [this](const Alert& a) {
    if (a.joint >= 0 && is_leg_joint(a.joint)) events_.fetch_or(kEvLegFault);
  });
  // safety.servo_temperature_guard: a leg servo at its limit -> stop first, then sit (heat is not instantaneous)
  sub_hot_ = ab.subscribe(AlertType::ServoOverheat, [this](const Alert& a) {
    if (a.severity == Severity::Critical && a.joint >= 0 && is_leg_joint(a.joint)) events_.fetch_or(kEvLegHot);
  });
}

SkillManager::~SkillManager() = default;

Skill& SkillManager::add(std::unique_ptr<Skill> s) {
  if (find(s->name())) throw std::runtime_error("skill '" + std::string(s->name()) + "' registered twice");
  skills_.push_back(std::move(s));
  return *skills_.back();
}

Skill* SkillManager::find(std::string_view n) const {
  for (auto& s : skills_)
    if (s->name() == n) return s.get();
  return nullptr;
}

std::vector<std::string> SkillManager::names() const {
  std::vector<std::string> v;
  for (auto& s : skills_) v.emplace_back(s->name());
  return v;
}

std::vector<std::string> SkillManager::load_config(const std::string& path, const std::string& exports_dir) {
  std::vector<std::string> warn;
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  nlohmann::json j = nlohmann::json::parse(f);
  std::string base = path.substr(0, path.find_last_of('/') + 1);
  auto resolve = [&](const std::string& p, const std::string& root) {
    if (p.rfind("@exports/", 0) == 0) return exports_dir + p.substr(8);  // johnny-rl's export dir
    if (p.empty() || p[0] == '/') return p;
    if (p.rfind("~/", 0) == 0) return std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + p.substr(1);
    return root + p;
  };
  std::shared_ptr<const policy::PolicyExport> squat_ex;
  const nlohmann::json policies = j.value("policies", nlohmann::json::object());  // named: items() must not dangle
  for (auto& [name, e] : policies.items()) {
    std::string dir = resolve(e.at("export").get<std::string>(), exports_dir + "/");
    std::shared_ptr<const policy::PolicyExport> ex;
    try {
      ex = std::make_shared<const policy::PolicyExport>(policy::PolicyExport::load(dir));
    } catch (const std::exception& err) {
      warn.push_back("skill '" + name + "': " + err.what() + " (not registered)");
      continue;
    }
    if (name == "walk") add(std::make_unique<WalkSkill>(ex));
    else if (name == "run") add(std::make_unique<RunSkill>(ex));
    else if (name == "squat") add(std::make_unique<SquatSkill>(ex)), squat_ex = ex;
    else if (name == "oneleg") add(std::make_unique<OneLegSkill>(ex));
    else if (name == "getup") add(std::make_unique<GetUpSkill>(ex));
    else warn.push_back("skill '" + name + "': unknown policy skill (walk, run, squat, oneleg, getup)");
  }
  const nlohmann::json keyframes = j.value("keyframes", nlohmann::json::array());
  for (auto& k : keyframes) {
    try {
      add(KeyframeSkill::load_file(resolve(k.get<std::string>(), base)));
    } catch (const std::exception& err) {
      warn.push_back(std::string("keyframe skill: ") + err.what());
    }
  }
  // safe_sit pose: explicit, or the squat reference at full depth (arms down) from the squat export
  if (j.contains("safe_sit")) {
    auto& ss = j["safe_sit"];
    JointTargets pose{};
    bool have = false;
    if (ss.contains("pose")) {
      for (auto& [jn, v] : ss["pose"].items()) {
        int idx = mjcf_index(jn);
        if (idx >= 0) pose[idx] = v.get<double>(), have = true;
      }
    } else if (squat_ex) {
      policy::SquatState st;
      st.command(ss.value("depth", 1.0));
      for (int i = 0; i < 200; ++i) {
        policy::JointVec ref = policy::squat_step(squat_ex->ref, squat_ex->squat, st, squat_ex->dt);
        for (int jj = 0; jj < kNumJoints; ++jj) pose[jj] = squat_ex->q_default[jj] + ref[jj];
      }
      have = true;
    }
    if (have)
      add(std::make_unique<SafeSitSkill>(pose, ss.value("duration_s", 2.5)));
    else
      warn.push_back("safe_sit: no pose and no squat export: not registered");
  }
  allow_chains = j.value("allow_transition_chains", allow_chains);
  // per-skill guard profiles: {"sit": {"overload": "alert", "overload_s": 5, "arm_contact": false}}
  const nlohmann::json guards = j.value("guards", nlohmann::json::object());
  for (auto& [name, g] : guards.items()) {
    if (name.rfind('_', 0) == 0) continue;  // "_note"
    Skill* sk = find(name);
    if (!sk) {
      warn.push_back("guards: unknown skill '" + name + "'");
      continue;
    }
    GuardProfile p = sk->guard_profile();
    std::string m = g.value("overload", std::string(p.overload == OverloadMode::Off     ? "off"
                                                    : p.overload == OverloadMode::Alert ? "alert"
                                                                                        : "ease"));
    if (m != "off" && m != "alert" && m != "ease") {
      warn.push_back("guards." + name + ": overload must be off / alert / ease");
      continue;
    }
    p.overload = m == "off" ? OverloadMode::Off : m == "alert" ? OverloadMode::Alert : OverloadMode::Ease;
    p.overload_s = g.value("overload_s", p.overload_s);
    p.arm_contact = g.value("arm_contact", p.arm_contact);
    sk->set_guard_profile(p);
  }
  return warn;
}

ResourceSet SkillManager::busy() const {
  ResourceSet r = 0;
  for (Skill* s : active_) r |= s->resources();
  return r;
}

std::string SkillManager::active() const {
  std::string s;
  for (Skill* a : active_) s += (s.empty() ? "" : "+") + std::string(a->name());
  return s.empty() ? "idle" : s;
}

bool SkillManager::operator_may_take_over() const {
  if (!plan_.empty() || !queued_.empty()) return false;
  for (Skill* a : active_)
    if (a != hold_ && a->name() != "relax") return false;
  return true;
}

std::string_view SkillManager::name() const { return main_ ? main_->name() : std::string_view("skills"); }

bool SkillManager::plan_chain(Posture from, const Skill& target, std::vector<Skill*>& chain) const {
  const PostureSet goal = target.preconditions().postures;
  auto norm = [](Posture p) { return p == Posture::Walking ? Posture::Standing : p; };
  from = norm(from);
  if (goal & posture_bit(from)) return true;
  // BFS over postures; edges = transition skills (result_posture) usable from a posture
  constexpr int N = kNumPostures;
  std::array<int, N> prev{};
  std::array<Skill*, N> via{};
  prev.fill(-2);
  std::queue<int> q;
  q.push(static_cast<int>(from));
  prev[static_cast<int>(from)] = -1;
  while (!q.empty()) {
    int p = q.front();
    q.pop();
    if (goal & posture_bit(static_cast<Posture>(p))) {
      std::vector<Skill*> rev;
      for (int x = p; prev[x] >= 0; x = prev[x]) rev.push_back(via[x]);
      chain.assign(rev.rbegin(), rev.rend());
      return true;
    }
    for (auto& s : skills_) {
      auto r = s->result_posture();
      if (!r || s.get() == &target) continue;
      if (!(s->preconditions().postures & posture_bit(static_cast<Posture>(p)))) continue;
      int n = static_cast<int>(norm(*r));
      if (prev[n] != -2) continue;
      prev[n] = p;
      via[n] = s.get();
      q.push(n);
    }
  }
  return false;
}

SkillManager::Result SkillManager::request(std::string_view name, const SkillParams& p) {
  return request(name, p, robot_.state().current());
}

SkillManager::Result SkillManager::request(std::string_view n, const SkillParams& p, const JohnnyState& s) {
  Result r;
  Skill* t = find(n);
  if (!t) {
    r.why.fail("unknown skill '%.40s'", std::string(n).c_str());
    last_ = r;
    publish(AlertType::Log, Severity::Warning, "skill " + std::string(n) + " " + r.str());
    return r;
  }
  r.chain.emplace_back(t->name());
  if (n == "estop") {  // always, immediately
    abort_all(s);
    start(t, p, s);
    r.status = Status::Accepted;
    last_ = r;
    return r;
  }
  // posture not classified yet (startup, or the classifier stage is off): wait for it, don't plan blind
  const bool posture_free = t == hold_ || n == "relax";
  if (s.posture == Posture::Unknown && !posture_free && !(t->preconditions().postures == kAnyPosture)) {
    queued_.push_back({t, p});
    r.status = Status::Queued;
    r.why.fail("posture not known yet");
    last_ = r;
    return r;
  }
  // already active: new parameters only
  if (std::find(active_.begin(), active_.end(), t) != active_.end() && plan_.empty()) {
    r.clamped = t->set_params(p);
    r.status = Status::Accepted;
    last_ = r;
    return r;
  }
  // conflicts
  std::vector<Skill*> conflicts;
  for (Skill* a : active_)
    if (a->resources() & t->resources()) conflicts.push_back(a);
  for (Skill* c : conflicts)
    if (c->interruptible() == Interruptible::Never) {
      queued_.push_back({t, p});
      r.status = Status::Queued;
      r.why.fail("waiting for %s (not interruptible)", std::string(c->name()).c_str());
      last_ = r;
      publish(AlertType::Log, Severity::Info, "skill " + std::string(n) + " " + r.str());
      return r;
    }
  // posture: plan transitions
  std::vector<Skill*> chain;
  if (!plan_chain(s.posture, *t, chain)) {
    r.why.fail("no transition from %s to a posture %s accepts", std::string(to_string(s.posture)).c_str(),
               std::string(t->name()).c_str());
    last_ = r;
    publish(AlertType::Log, Severity::Warning, "skill " + std::string(n) + " " + r.str());
    return r;
  }
  if (!allow_chains && !chain.empty()) {
    std::string via;
    for (Skill* c : chain) via += std::string(c->name()) + " -> ";
    r.why.fail("posture %s: %s can't start; chains off (--no-chain)", std::string(to_string(s.posture)).c_str(),
               std::string(t->name()).c_str());
    r.why.fail("would run %s%s", via.c_str(), std::string(t->name()).c_str());
    last_ = r;
    publish(AlertType::Log, Severity::Warning, "skill " + std::string(n) + " " + r.str());
    return r;
  }
  // other preconditions: the first skill must be able to run now (posture checked by the plan)
  Skill* first = chain.empty() ? t : chain.front();
  Readiness ready = first->canRun(s);
  Readiness rest;
  for (int i = 0; i < ready.n; ++i)
    if (std::string_view(ready.reasons[i].data()).rfind("posture ", 0) != 0) rest.fail("%s", ready.reasons[i].data());
  if (first != t) {  // the target's non-posture reasons too (battery, faults): don't start a chain for nothing
    Readiness tr = t->canRun(s);
    for (int i = 0; i < tr.n; ++i)
      if (std::string_view(tr.reasons[i].data()).rfind("posture ", 0) != 0) rest.fail("%s", tr.reasons[i].data());
  }
  if (!rest.ok) {
    r.why = rest;
    last_ = r;
    publish(AlertType::Log, Severity::Warning, "skill " + std::string(n) + " " + r.str());
    return r;
  }
  // run starts only from a running walk (via the hand-over); from anything else walk comes first
  if (t->name() == "run" && !(main_ && (main_->name() == "walk" || main_->name() == "run"))) {
    if (!allow_chains) {
      r.why.fail("run needs a running walk; chains off: request walk first");
      last_ = r;
      publish(AlertType::Log, Severity::Warning, "skill " + std::string(n) + " " + r.str());
      return r;
    }
    if (Skill* w = find("walk")) chain.push_back(w);
  }
  r.chain.clear();
  for (Skill* c : chain) r.chain.emplace_back(c->name());
  r.chain.emplace_back(t->name());
  r.clamped = t->set_params(p);
  // a chain or a conflict: exit the conflicting skills at a safe moment, then run the plan
  plan_.clear();
  for (Skill* c : chain) plan_.push_back({c, SkillParams{}});  // transitions (and walk before run) with neutral params
  plan_.push_back({t, p});
  for (Skill* c : chain)  // transitions claim everything they touch
    for (Skill* a : active_)
      if (a->resources() & c->resources() && std::find(conflicts.begin(), conflicts.end(), a) == conflicts.end())
        conflicts.push_back(a);
  for (Skill* c : conflicts)
    if (!hot_pair(c, chain.empty() ? t : chain.front())) c->request_exit();  // hand-overs are driven by step()
  r.status = Status::Accepted;
  last_ = r;
  publish(AlertType::Log, Severity::Info, "skill " + std::string(n) + " " + r.str());
  return r;
}

bool SkillManager::hot_pair(const Skill* out, const Skill* in) {
  // walk <-> run: speed-matched hand-over with the gait phase carried over (johnny-rl: 0/30 falls both ways)
  return dynamic_cast<const PolicySkill*>(out) && dynamic_cast<const PolicySkill*>(in) &&
         (out->name() == "run" || in->name() == "run");
}

void SkillManager::start(Skill* s, const SkillParams& p, const JohnnyState& st, double hot_phase) {
  if (auto* ps = dynamic_cast<PolicySkill*>(s); ps && hot_phase >= 0) ps->set_hot_start(hot_phase, handover_v);
  s->set_params(p);
  s->enter(ctx_, st);
  active_.push_back(s);
  if (s->resources() & kLegs || active_.size() == 1) main_ = s;
  publish(AlertType::SkillChanged, Severity::Info, std::string(s->name()) + " (" + resources_to_string(s->resources()) + ")");
}

void SkillManager::finish(Skill* s, const JohnnyState& st, bool to_hold) {
  if (s->done() || s->failed()) {
    ++st_.finished_seq;
    std::snprintf(st_.finished.data(), st_.finished.size(), "%s", std::string(s->name()).c_str());
    st_.finished_ok = !s->failed();
    std::snprintf(st_.finished_reason.data(), st_.finished_reason.size(), "%s", std::string(s->failure()).c_str());
  }
  s->exit(ctx_);
  active_.erase(std::remove(active_.begin(), active_.end(), s), active_.end());
  if (main_ == s) main_ = active_.empty() ? nullptr : active_.front();
  if (to_hold && s != hold_ && s->name() != "relax" && s->name() != "estop") {
    ResourceSet r = s->resources();
    if (std::find(active_.begin(), active_.end(), hold_) != active_.end()) {
      r |= hold_->resources();
      finish(hold_, st, false);
    }
    hold_->claim(r);
    start(hold_, {}, st);
  }
}

void SkillManager::abort_all(const JohnnyState& st) {
  plan_.clear();
  queued_.clear();
  while (!active_.empty()) finish(active_.back(), st, false);
}

void SkillManager::publish(AlertType t, Severity sev, const std::string& text) {
  robot_.alerts().publish(Alert::make(t, sev, "skills", text));
}

void SkillManager::handle_alert_flags(const JohnnyState& st) {
  std::uint32_t ev = events_.exchange(0);
  if (!ev) return;
  if (ev & kEvFell) {
    abort_all(st);
    if (Skill* r = find("relax")) start(r, {}, st);
    publish(AlertType::Log, Severity::Warning, find("getup") ? "fell: relaxed, getup available" : "fell: relaxed");
    return;
  }
  const bool on_legs = main_ && (main_->resources() & kLegs) && main_->name() != "safe_sit" &&
                       main_->name() != "relax" && main_->name() != "estop";
  if (!(ev & (kEvCritical | kEvLegFault | kEvLegHot)) || !on_legs) return;
  const char* why = ev & kEvLegFault ? "leg servo fault" : ev & kEvCritical ? "battery critical" : "leg servo hot";
  Skill* to = find("safe_sit");
  if (!to) to = hold_;
  auto* pol = dynamic_cast<PolicySkill*>(main_);
  if ((ev & (kEvCritical | kEvLegHot)) && !(ev & kEvLegFault) && pol && pol->learned()) {
    // the policy is healthy: stop it first (standing still for 1 s), then crouch from its target (johnny-rl: a
    // crouch started mid-stride falls 7-8/10, after stopping 0/30). From run: hand over to walk, which stops.
    plan_.clear();
    queued_.clear();
    if (main_->name() == "run") {
      if (Skill* w = find("walk")) plan_.push_back({w, SkillParams{}});
    } else {
      main_->request_exit();
    }
    if (to == hold_) hold_->claim(kAllLimbs);
    plan_.push_back({to, SkillParams{}});
    publish(AlertType::Log, Severity::Warning, std::string(why) + ": stopping, then " + std::string(to->name()));
    return;
  }
  // a leg servo fault (or no running policy): crouch at once from the current target, accepting the risk
  abort_all(st);
  if (to == hold_) hold_->claim(kAllLimbs);
  start(to, {}, st, -1);
  publish(AlertType::Log, Severity::Warning,
          std::string(why) + ": " + std::string(to->name()));
}

void SkillManager::enter(Robot&, const JohnnyState& s) {
  entered_ = true;
  last_state_ = s;
}

void SkillManager::leave() {
  // the loop dropped to Monitor (torque off / e-stop / operator): stop everything, no torque writes
  plan_.clear();
  queued_.clear();
  for (Skill* s : active_) s->exit(ctx_);
  active_.clear();
  main_ = nullptr;
  entered_ = false;
}

void SkillManager::on_command(const Command& c) {
  const JohnnyState& s = robot_.state().current();
  switch (c.kind) {
    case Command::Kind::Skill: {
      SkillParams p{c.vx, c.vy, c.yaw, c.depth, c.side};
      req_id_ = c.req_id;
      request(std::string_view(c.skill.data()), p, s);
      last_dirty_ = true;
      if (c.vx != 0 || c.vy != 0 || c.yaw != 0) vel_tick_ = tick_, vel_live_ = true;
      break;
    }
    case Command::Kind::SkillStop:
      if (main_ && main_->name() == "run") {
        request("walk", {}, s);  // run never stops: hand over to walk, which stands
      } else if (main_ && dynamic_cast<PolicySkill*>(main_)) {
        main_->request_exit();
      } else if (main_) {
        request("hold", {}, s);
      }
      break;
    case Command::Kind::Velocity:
      if (main_ && (main_->name() == "walk" || main_->name() == "run")) {
        main_->set_params(SkillParams{c.vx, c.vy, c.yaw, 0, 0});
        vel_tick_ = tick_;
        vel_live_ = true;
      }
      break;
    default: break;
  }
  publish_status();
}

void SkillManager::publish_status() {
  // no allocation on the per-tick path: the request text is formatted only when a request happened
  if (last_dirty_) {
    last_dirty_ = false;
    st_.last_req_id = req_id_;
    st_.last_status = static_cast<std::uint8_t>(last_.status);
    st_.last_clamped = last_.clamped;
    std::snprintf(st_.last_text.data(), st_.last_text.size(), "%s", last_.str().c_str());
  }
  int n = 0;
  st_.active[0] = 0;
  for (Skill* a : active_) {
    auto nm = a->name();
    n += std::snprintf(st_.active.data() + n, st_.active.size() - static_cast<std::size_t>(n), "%s%.*s", n ? "+" : "",
                       static_cast<int>(nm.size()), nm.data());
    if (n >= static_cast<int>(st_.active.size()) - 1) break;
  }
  if (active_.empty()) std::snprintf(st_.active.data(), st_.active.size(), "idle");
  auto mn = main_ ? main_->name() : std::string_view();
  std::snprintf(st_.main.data(), st_.main.size(), "%.*s", static_cast<int>(mn.size()), mn.data());
  bool settled = false;
  st_.cmd = {0, 0, 0};
  if (auto* ps = dynamic_cast<PolicySkill*>(main_)) {
    settled = ps->phase() == PolicySkill::Phase::Run;
    for (int k = 0; k < 3; ++k) st_.cmd[k] = ps->command()[k];
  } else if (auto* ks = dynamic_cast<KeyframeSkill*>(main_)) settled = ks->finished_motion();
  else if (main_) settled = !main_->done();
  st_.main_settled = settled;
  st_.busy = !plan_.empty() || !queued_.empty();
  ++st_.seq;
  status_.store(st_);
}

void SkillManager::step(const JohnnyState& s, const Command&, JointTargets& desired, JointMask& drive) {
  ++tick_;
  ctx_.dt = 0.02;
  handle_alert_flags(s);
  // velocity stream decays to zero if not refreshed
  if (vel_live_ && tick_ - vel_tick_ > static_cast<std::uint64_t>(velocity_timeout_ticks)) {
    vel_live_ = false;
    if (main_ && main_->name() == "walk") main_->set_params({});
  }
  // run the plan when everything it needs is free (conflicting skills exit at a safe moment)
  if (!plan_.empty()) {
    Planned next = plan_.front();
    bool ready = true;
    double hot_phase = -1;
    std::vector<Skill*> out;
    for (Skill* a : active_) {
      if (!(a->resources() & next.skill->resources())) continue;
      out.push_back(a);
      if (hot_pair(a, next.skill)) {
        auto* pa = static_cast<PolicySkill*>(a);
        if (!pa->learned()) {
          ready = false;  // e.g. walk still blending in before a run: wait until it runs
        } else if (!pa->in_handover()) {
          pa->request_handover(handover_v);
          ready = false;
        } else if (!pa->can_exit_now()) {
          ready = false;
        } else {
          hot_phase = pa->gait_phase();
        }
      } else if (!a->can_exit_now()) {
        ready = false;
      }
    }
    if (ready) {
      for (Skill* a : out) finish(a, s, false);
      plan_.pop_front();
      start(next.skill, next.params, s, hot_phase);
    }
  }
  // finished / failed skills -> next in the plan or Hold
  for (std::size_t i = 0; i < active_.size();) {
    Skill* a = active_[i];
    if (a->failed() || a->done()) {
      if (a->failed())
        publish(AlertType::Log, Severity::Warning, std::string(a->name()) + " failed: " + std::string(a->failure()));
      bool next_planned = !plan_.empty() && (plan_.front().skill->resources() & a->resources());
      finish(a, s, !next_planned);
      if (next_planned) {
        Planned nx = plan_.front();
        plan_.pop_front();
        start(nx.skill, nx.params, s, -1);
      }
      i = 0;
      continue;
    }
    ++i;
  }
  // queued behind a never-interruptible skill
  if (!queued_.empty()) {
    bool blocked = s.posture == Posture::Unknown;
    for (Skill* a : active_) blocked |= a->interruptible() == Interruptible::Never;
    if (!blocked) {
      Planned q = queued_.front();
      queued_.pop_front();
      request(q.skill->name(), q.params, s);
    }
  }
  // targets: each skill writes only its own joints
  for (Skill* a : active_) {
    JointTargets d = s.q;
    JointMask m{};
    a->step(s, d, m);
    JointMask own = joints_of(a->resources());
    for (int j = 0; j < kNumJoints; ++j)
      if (own[j] && m[j]) desired[j] = d[j], drive[j] = true;
  }
  last_state_ = s;
  if ((tick_ & 1u) == 0) publish_status();  // 25 Hz is plenty for goal tracking (string formatting)
}

bool SkillManager::learned() const {
  for (Skill* a : active_)
    if (a->learned()) return true;
  return false;
}

bool SkillManager::limits(JointTargets& lo, JointTargets& hi) const {
  return main_ && main_->limits(lo, hi);
}

std::uint32_t SkillManager::limits_version() const {
  // changes with the main skill and with its own version
  return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(main_) * 2654435761u) ^
         (main_ ? main_->limits_version() : 0u);
}

GuardProfile SkillManager::guard_profile() const {
  GuardProfile g = main_ ? main_->guard_profile() : GuardProfile{};
  bool arms_owned = false, arms_free = true;
  for (Skill* a : active_)
    if (a->resources() & kArms) {
      arms_owned = true;
      arms_free = arms_free && a->guard_profile().arm_contact;
    }
  g.arm_contact = arms_owned && arms_free;
  return g;
}

bool SkillManager::fall_detection() const {
  for (Skill* a : active_)
    if (!a->preconditions().fall_detection) return false;
  return true;
}

}  // namespace johnny
