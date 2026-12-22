#include "control/control_loop.h"

#include <cstdio>

#include "core/rt.h"
#include "kinematics/kinematics.h"
#ifdef JOHNNY_HAVE_MUJOCO
#include "collision/self_collision.h"
#endif

namespace johnny {
namespace {
class FnStage final : public IStage {
 public:
  FnStage(std::string_view name, bool essential, std::function<void(TickContext&)> fn,
          std::function<void(const nlohmann::json&)> cfg = {})
      : name_(name), essential_(essential), fn_(std::move(fn)), cfg_(std::move(cfg)) {}
  std::string_view name() const override { return name_; }
  bool essential() const override { return essential_; }
  bool implemented() const override { return static_cast<bool>(fn_); }
  void configure(const nlohmann::json& p) override {
    if (cfg_) cfg_(p);
  }
  void run(TickContext& c) override { fn_(c); }

 private:
  std::string_view name_;
  bool essential_;
  std::function<void(TickContext&)> fn_;
  std::function<void(const nlohmann::json&)> cfg_;
};
/// safety.self_collision: implemented only when a checker is attached (MuJoCo build).
class CollisionStage final : public IStage {
 public:
  CollisionStage(std::string_view name, std::function<bool()> available, std::function<void(TickContext&)> fn,
                 std::function<void(const nlohmann::json&)> cfg)
      : name_(name), available_(std::move(available)), fn_(std::move(fn)), cfg_(std::move(cfg)) {}
  CollisionStage(std::function<bool()> available, std::function<void(TickContext&)> fn,
                 std::function<void(const nlohmann::json&)> cfg)
      : name_("self_collision"), available_(std::move(available)), fn_(std::move(fn)), cfg_(std::move(cfg)) {}
  std::string_view name() const override { return name_; }
  bool essential() const override { return false; }
  bool implemented() const override { return available_(); }
  void configure(const nlohmann::json& p) override { cfg_(p); }
  void run(TickContext& c) override { fn_(c); }

 private:
  std::string_view name_;
  std::function<bool()> available_;
  std::function<void(TickContext&)> fn_;
  std::function<void(const nlohmann::json&)> cfg_;
};
/// Non-owning handle that makes the long-lived skill manager the active source.
class SkillSourceRef final : public TargetSource {
 public:
  explicit SkillSourceRef(TargetSource& m) : m_(m) {}
  std::string_view name() const override { return m_.name(); }
  void enter(Robot& r, const JohnnyState& s) override { m_.enter(r, s); }
  void step(const JohnnyState& s, const Command& c, JointTargets& d, JointMask& m) override { m_.step(s, c, d, m); }
  bool learned() const override { return m_.learned(); }
  void leave() override { m_.leave(); }
  void on_command(const Command& c) override { m_.on_command(c); }
  bool limits(JointTargets& lo, JointTargets& hi) const override { return m_.limits(lo, hi); }
  std::uint32_t limits_version() const override { return m_.limits_version(); }
  bool fall_detection() const override { return m_.fall_detection(); }
  double rate_limit_rad_s() const override { return m_.rate_limit_rad_s(); }
  bool operator_may_take_over() const override { return m_.operator_may_take_over(); }
  GuardProfile guard_profile() const override { return m_.guard_profile(); }
  TargetSource& target() { return m_; }

 private:
  TargetSource& m_;
};
}  // namespace

void MonitorSource::step(const JohnnyState& s, const Command&, JointTargets& desired, JointMask& drive) {
  desired = s.q;
  drive.fill(false);
}

void HoldSource::enter(Robot& robot, const JohnnyState& s) {
  for (int j = 0; j < kNumJoints; ++j) {
    mask_[j] = s.online[j];
    q_[j] = s.q[j];
    if (mask_[j]) robot.joint(j).setTarget(q_[j]);
  }
  JointBus& jb = robot.jointBus();
  jb.prepareForControl();
  jb.writeTargets(mask_);
  jb.setTorque(true, mask_);
}

void HoldSource::step(const JohnnyState&, const Command&, JointTargets& desired, JointMask& drive) {
  desired = q_;
  drive = mask_;
}

void OperatorSource::enter(Robot& robot, const JohnnyState& s) {
  for (int j = 0; j < kNumJoints; ++j) {
    drive_[j] = s.online[j] && s.torque[j];
    q_[j] = s.q[j];
  }
  robot.jointBus().prepareForControl();  // acc = speed = 0 (a Studio set_position / wiggle may have left them set)
  apply_staged();
}

void OperatorSource::set(std::uint32_t mask, const std::array<double, kNumJoints>& q) {
  for (int j = 0; j < kNumJoints; ++j)
    if (mask & (1u << j)) staged_q_[j] = q[j];
  staged_set_ |= mask;
  staged_release_ &= ~mask;
}

void OperatorSource::release(std::uint32_t mask) {
  staged_release_ |= mask;
  staged_set_ &= ~mask;
}

void OperatorSource::apply_staged() {
  for (int j = 0; j < kNumJoints; ++j) {
    const std::uint32_t b = 1u << j;
    if (staged_set_ & b) {
      q_[j] = staged_q_[j];
      drive_[j] = true;
    }
    if (staged_release_ & b) drive_[j] = false;
  }
  staged_set_ = staged_release_ = 0;
}

void OperatorSource::step(const JohnnyState& s, const Command&, JointTargets& desired, JointMask& drive) {
  apply_staged();
  for (int j = 0; j < kNumJoints; ++j) desired[j] = drive_[j] ? q_[j] : s.q[j];
  drive = drive_;
}

ControlLoop::ControlLoop(Robot& robot, SafetyConfig sc, Options opt)
    : robot_(robot), opt_(opt), safety_(robot.config(), sc), rate_(opt.hz),
      source_(std::make_unique<MonitorSource>()) {
  base_fall_detection_ = sc.fall_detection;
  base_rate_limit_ = sc.rate_limit_rad_s;
  ctx_.dt = 1.0 / opt_.hz;
  build_pipeline();
}

std::vector<std::string> ControlLoop::configure(const RtLoopConfig& cfg) {
  opt_.overrun_risk_fraction = cfg.overrun_risk_fraction;
  return pipeline_.configure(cfg.tree);
}

void ControlLoop::publish_guard_events() {
  for (int i = 0; i < guard_.n_events(); ++i) {
    const ServoGuard::Event& e = guard_.event(i);
    char txt[96];
    if (e.type == AlertType::ServoOverheat)
      std::snprintf(txt, sizeof txt, "joint %d at %.0f C (limit %d)%s", e.joint, e.value, guard_.params().limit_c,
                    is_leg_joint(e.joint) ? ": leg, sitting down" : "");
    else
      std::snprintf(txt, sizeof txt, "joint %d load %.0f %%%s", e.joint, e.value * 100,
                    source_->guard_profile().overload == OverloadMode::Ease ? ": easing" : "");
    robot_.alerts().publish(Alert::make(e.type, e.sev, "safety", txt, e.value, e.joint));
  }
  guard_.clear_events();
}

void ControlLoop::build_pipeline() {
  Pipeline& P = pipeline_;
  using Fn = std::function<void(TickContext&)>;
  auto leaf = [&P](Pipeline::NodeId g, std::string_view n, bool e, Fn f,
                   std::function<void(const nlohmann::json&)> cfg = {}) {
    P.add(std::make_unique<FnStage>(n, e, std::move(f), std::move(cfg)), g);
  };
  const Fn planned{};  // listed in the tree, not implemented yet

  // ---- input
  auto input = P.group("input");
  leaf(input, "drain_commands", true, [this](TickContext&) {
    while (auto c = commands_.pop()) handle(*c);
  });

  // ---- sensing
  auto sensing = P.group("sensing");
  leaf(sensing, "bus_read_fast", true, [this](TickContext& c) {
    Nanos t = now_ns();
    try {
      c.fresh = robot_.jointBus().readFast();
    } catch (const std::exception&) {
      c.bus_ok = false;  // adapter unplugged / port error
    }
    c.t_obs = robot_.jointBus().lastReadTime();
    c.read_us = static_cast<float>(ns_to_us(now_ns() - t));
  });
  leaf(sensing, "imu_snapshot", true, [this](TickContext& c) {
    c.imu = robot_.imu().state();
    c.battery = robot_.battery().status();
  });

  // ---- estimation
  auto est = P.group("estimation");
  leaf(est, "core", true, [this](TickContext& c) {
    StateEstimator::Inputs in;
    in.tick = c.tick;
    in.t = c.t0;
    in.t_obs = c.t_obs;
    in.joints = &robot_.joints();
    in.imu = c.imu;
    in.battery = c.battery;
    in.safety_flags = prev_flags_;
    in.tilt_deg = prev_tilt_;
    in.active_skill = source_->name();
    robot_.state().estimate_core(in);
  });
  P.add(std::make_unique<CollisionStage>(  // same "implemented only when attached" shape
            "foot_contact", [this] { return kin_ != nullptr; },
            [this](TickContext& tc) {
              JohnnyState& s = robot_.state().current();
              kin_->compute(s.q);
              FootContact prev;
              prev.left = s.contact_l;
              prev.right = s.contact_r;
              FootContact fc = foot_contact_track(*kin_, s.imu.gravity_b, prev, fc_params_);
              s.kin_valid = true;
              s.contact_l = fc.left;
              s.contact_r = fc.right;
              s.contact_conf = fc.confidence;
              odom_.update(*kin_, fc.left, fc.right, s.imu.gyro_b, s.imu.gravity_b, s.imu.yaw, tc.dt);
              s.odom_valid = odom_.valid();
              s.odom_fwd = odom_.forward();
              s.odom_lat = odom_.lateral();
              s.odom_x = odom_.x();
              s.odom_y = odom_.y();
              s.foot_h_l = fc.height_l;
              s.foot_h_r = fc.height_r;
              const Vec3& c = kin_->com();
              s.com_b = {c[0], c[1], c[2]};
              // COM height along -gravity above the ground (lowest sole point)
              const Vec3& g = s.imu.gravity_b;
              double n = norm(g);
              double ground = -1e9;
              for (auto& foot : kin_->soles())
                for (auto& p : foot) ground = std::max(ground, (p[0] * g[0] + p[1] * g[1] + p[2] * g[2]) / n);
              s.com_h = ground - (c[0] * g[0] + c[1] * g[1] + c[2] * g[2]) / n;
            },
            [this](const nlohmann::json& p) {
              fc_params_.contact_m = p.value("contact_m", fc_params_.contact_m);
              fc_params_.gap_full_m = p.value("gap_full_m", fc_params_.gap_full_m);
              fc_params_.release_m = p.value("release_m", fc_params_.release_m);
            }),
        est);
  leaf(est, "posture_classify", false, [this](TickContext& c) { robot_.state().update_posture(c.dt); });
  P.add(std::make_unique<FnStage>(
            "unexpected_contact", false,
            [this](TickContext& c) {
              JohnnyState& s = robot_.state().current();
              const std::uint8_t fire = contact_.update(s, c.dt, source_->guard_profile().arm_contact);
              if (!fire) return;
              char txt[96];
              int n = 0;
              if (fire & ContactDetector::kBlocked) n += std::snprintf(txt + n, sizeof txt - n, "arm blocked ");
              if (fire & ContactDetector::kBump) n += std::snprintf(txt + n, sizeof txt - n, "body bump ");
              int first = -1;
              for (int j = 0; j < kNumJoints; ++j)
                if (s.contact_joints & (1u << j)) {
                  first = j;
                  break;
                }
              if (first >= 0) std::snprintf(txt + n, sizeof txt - n, "(joint %d)", first);
              robot_.alerts().publish(
                  Alert::make(AlertType::UnexpectedContact, Severity::Warning, "estimation", txt, fire, first));
            },
            [this](const nlohmann::json& p) {
              ContactParams& q = contact_.params();
              q.arm_err_rad = p.value("arm_err_rad", q.arm_err_rad);
              q.arm_err_s = p.value("arm_err_s", q.arm_err_s);
              q.arm_load = p.value("arm_load", q.arm_load);
              q.bump_gyro_rad_s = p.value("bump_gyro_rad_s", q.bump_gyro_rad_s);
              q.cooldown_s = p.value("cooldown_s", q.cooldown_s);
            }),
        est);

  // ---- control
  auto control = P.group("control");
  leaf(control, "skill_step", true, [this](TickContext& c) {
    Nanos t = now_ns();
    if (pending_) switch_source(std::move(pending_));
    source_->step(robot_.state().current(), last_cmd_, c.desired, c.drive);
    // per-source safety settings (policy ctrl range, per-skill fall flag)
    if (source_->limits_version() != limits_ver_) {
      limits_ver_ = source_->limits_version();
      JointTargets lo, hi;
      if (source_->limits(lo, hi))
        safety_.set_limits(lo, hi);
      else
        safety_.restore_limits();
    }
    safety_.config().fall_detection = base_fall_detection_ && source_->fall_detection();
    const double rl = source_->rate_limit_rad_s();
    safety_.config().rate_limit_rad_s = rl > 0 ? rl : base_rate_limit_;
    c.compute_us = static_cast<float>(ns_to_us(now_ns() - t));
  });

  // ---- safety (order matters: watchdogs, latches, then rate limit before clamp as in the sim)
  auto safety = P.group("safety");
  leaf(safety, "watchdogs", true, [this](TickContext& c) {
    SafetyInput si;
    si.t = now_ns();
    si.desired = c.desired;
    si.imu = c.imu;
    si.power.ok = c.battery.ok;
    si.power.t = c.battery.t;
    si.power.bus_v = c.battery.voltage;
    si.power.current_a = c.battery.current;
    safety_.begin(si, c.dt);
    safety_.watchdogs();
  });
  leaf(safety, "estop", true, [this](TickContext&) { safety_.estop(); });
  leaf(safety, "fall_detect", false, [this](TickContext&) {
    if (safety_.config().fall_detection) safety_.fall_detect();
  });
  leaf(safety, "battery_cutoff", true, [this](TickContext&) { safety_.battery_cutoff(); });
  {
    auto guard_cfg = [this](const nlohmann::json& p) {
      ServoGuardParams& g = guard_.params();
      g.limit_c = p.value("limit_c", g.limit_c);
      g.shutdown_c = p.value("shutdown_c", g.shutdown_c);
      g.hyst_c = p.value("hyst_c", g.hyst_c);
      g.confirm_reads = p.value("confirm_reads", g.confirm_reads);
      g.overload_frac = p.value("overload_frac", g.overload_frac);
      g.overload_s = p.value("overload_s", g.overload_s);
      g.clear_frac = p.value("clear_frac", g.clear_frac);
      g.backoff_rad = p.value("backoff_rad", g.backoff_rad);
      g.alert_cooldown_s = p.value("alert_cooldown_s", g.alert_cooldown_s);
    };
    P.add(std::make_unique<FnStage>("servo_temperature_guard", false,
                                    [this](TickContext&) {
                                      safety_.add_flags(guard_.temperature(robot_.state().current(), safety_.work()));
                                      publish_guard_events();
                                    },
                                    guard_cfg),
          safety);
    P.add(std::make_unique<FnStage>("servo_overload_guard", false,
                                    [this](TickContext& c) {
                                      safety_.add_flags(guard_.overload(robot_.state().current(), safety_.work(),
                                                                        source_->guard_profile(), c.dt));
                                      publish_guard_events();
                                    },
                                    guard_cfg),
          safety);
  }
  leaf(safety, "rate_limit", true, [this](TickContext&) { safety_.rate_limit(); });
  leaf(safety, "joint_limits", true, [this](TickContext& c) {
    safety_.joint_limits();
    c.safety = safety_.finish();
    JohnnyState& s = robot_.state().current();
    s.safety_flags = c.safety.flags;
    s.tilt_deg = c.safety.tilt_deg;
  });
  P.add(std::make_unique<CollisionStage>(
            [this] { return collision_ != nullptr; },
            [this](TickContext& c) {
#ifdef JOHNNY_HAVE_MUJOCO
              if (!collision_ || c.safety.torque_off) return;
              JohnnyState& s = robot_.state().current();
              bool any_drive = false;
              JointTargets pose{};
              for (int j = 0; j < kNumJoints; ++j) {
                pose[j] = c.drive[j] ? c.safety.targets[j] : s.q[j];
                any_drive |= c.drive[j];
              }
              if (!any_drive) return;  // monitor: nothing commanded
              int n = collision_->check(pose, coll_.margin_m);
              s.self_collision_pairs = static_cast<std::uint32_t>(n);
              s.self_collision_min_dist = collision_->min_dist();
              if (n == 0) {
                last_safe_ = c.safety.targets;
                return;
              }
              ++coll_ticks_;
              s.self_collision_ticks = coll_ticks_;
              const bool block = source_->learned() ? coll_.block_policy : coll_.block_scripted;
              c.safety.flags |= kFlagSelfCollision;
              s.safety_flags |= kFlagSelfCollision;
              if (block) {
                c.safety.targets = last_safe_;
                safety_.override_targets(last_safe_);
              }
              if (!coll_alerted_) {  // once per source entry; the running count is in JohnnyState
                coll_alerted_ = true;
                std::string txt = std::string(block ? "blocked: " : "") + collision_->describe();
                robot_.alerts().publish(Alert::make(AlertType::SelfCollision,
                                                    block ? Severity::Warning : Severity::Info, "safety", txt,
                                                    collision_->min_dist()));
              }
#else
              (void)c;
              (void)collision_;  // uses the capture: no MuJoCo, the stage is never "implemented"
#endif
            },
            [this](const nlohmann::json& p) {
              coll_.block_policy = p.value("mode_policy", std::string("alert")) == "block";
              coll_.block_scripted = p.value("mode_scripted", std::string("block")) == "block";
              coll_.margin_m = p.value("margin_m", 0.0);
            }),
        safety);

  // ---- output
  auto output = P.group("output");
  leaf(output, "bus_write", true, [this](TickContext& c) {
    Nanos t = now_ns();
    if (c.bus_ok) {
      JointBus& jb = robot_.jointBus();
      try {
        auto edge = torque_off_edge_.update(c.safety.torque_off);
        if (c.safety.torque_off) {
          if (edge == EdgeTrigger::Edge::Rising || c.tick % static_cast<std::uint64_t>(opt_.torque_off_repeat) == 0)
            jb.setTorque(false);
          c.torque_cut = edge == EdgeTrigger::Edge::Rising;
          if (source_->name() != "monitor") pending_ = std::make_unique<MonitorSource>();
        } else {
          bool any = false;
          for (int j = 0; j < kNumJoints; ++j)
            if (c.drive[j]) {
              robot_.joint(j).setTarget(c.safety.targets[j]);
              any = true;
            }
          if (any) jb.writeTargets(c.drive);
        }
      } catch (const std::exception&) {
        c.bus_ok = false;
      }
    }
    c.t_write = now_ns();
    c.write_us = static_cast<float>(ns_to_us(c.t_write - t));
  });
  leaf(output, "publish_state", true, [this](TickContext& c) {
    JohnnyState& s = robot_.state().current();
    s.t_write = c.t_write;
    s.read_us = c.read_us;
    s.compute_us = c.compute_us;
    s.write_us = c.write_us;
    s.period_us = last_period_us_;
    s.overruns = static_cast<std::uint32_t>(rate_.overruns());
    for (int j = 0; j < kNumJoints; ++j) s.target[j] = robot_.joint(j).target();
    const auto& bs = robot_.bus().stats();
    s.bus_errors = bs.timeouts + bs.missing_replies + bs.servo_errors;
    robot_.state().publish();
  });

  // ---- housekeeping: after the write, so it never adds obs->write latency
  auto hk = P.group("housekeeping");
  leaf(
      hk, "bus_read_slow", false,
      [this](TickContext& c) {
        Nanos t = now_ns();
        if (c.bus_ok) {
          try {
            robot_.jointBus().readSlow(opt_.slow_per_tick);
          } catch (const std::exception&) {
            c.bus_ok = false;
          }
        }
        c.slow_us = static_cast<float>(ns_to_us(now_ns() - t));
        robot_.state().current().slow_us = c.slow_us;
      },
      [this](const nlohmann::json& p) { opt_.slow_per_tick = p.value("servos_per_tick", opt_.slow_per_tick); });
  leaf(hk, "log_frame", false, [this](TickContext&) { robot_.telemetry().push(robot_.state().current()); });
}

void ControlLoop::setSource(std::unique_ptr<TargetSource> src) { pending_ = std::move(src); }

void ControlLoop::switch_source(std::unique_ptr<TargetSource> src) {
  if (source_) source_->leave();
  source_ = std::move(src);
  limits_ver_ = ~0u;
  const JohnnyState& s = robot_.state().current();
  safety_.reset(s.q);
  last_safe_ = s.q;
  coll_ticks_ = 0;
  coll_alerted_ = false;
  source_->enter(robot_, s);
  robot_.alerts().publish(Alert::make(AlertType::SkillChanged, Severity::Info, "control", source_->name()));
}

void ControlLoop::handle(const Command& c) {
  AlertBus& ab = robot_.alerts();
  switch (c.kind) {
    case Command::Kind::EStop:
      estop_req_.store(false, std::memory_order_release);
      safety_.trigger_estop();
      ab.publish(Alert::make(AlertType::EStop, Severity::Critical, "control", "emergency stop"));
      break;
    case Command::Kind::ClearFaults:
      safety_.clear_latched();
      pending_ = std::make_unique<MonitorSource>();
      break;
    case Command::Kind::Monitor: pending_ = std::make_unique<MonitorSource>(); break;
    case Command::Kind::Hold:
      if (!(safety_.latched() & kFlagTorqueOff)) pending_ = std::make_unique<HoldSource>();
      break;
    case Command::Kind::TorqueOff:
      robot_.jointBus().setTorque(false);
      pending_ = std::make_unique<MonitorSource>();
      break;
    case Command::Kind::Velocity:
      last_cmd_ = c;
      source_->on_command(c);
      break;
    case Command::Kind::Skill:
    case Command::Kind::SkillStop:
      if (!skills_) {
        ab.publish(Alert::make(AlertType::Log, Severity::Warning, "control", "no skill layer: command ignored"));
        break;
      }
      if (safety_.latched() & kFlagTorqueOff) {
        ab.publish(Alert::make(AlertType::Log, Severity::Warning, "control", "torque off latched: clear faults first"));
        break;
      }
      if (!dynamic_cast<SkillSourceRef*>(source_.get()) && !dynamic_cast<SkillSourceRef*>(pending_.get()))
        pending_ = std::make_unique<SkillSourceRef>(*skills_);
      skills_->on_command(c);
      break;
    case Command::Kind::OperatorJoints:
    case Command::Kind::OperatorTorque:
    case Command::Kind::OperatorHold: {
      const bool torque_off_cmd = c.kind == Command::Kind::OperatorTorque && !c.torque_on;
      if (torque_off_cmd) {  // always wins; never refused
        JointMask m{};
        for (int j = 0; j < kNumJoints; ++j) m[j] = (c.mask >> j) & 1u;
        robot_.jointBus().setTorque(false, m);
        if (!source_->operator_may_take_over() || (pending_ && !pending_->operator_may_take_over())) {
          robot_.jointBus().setTorque(false);  // a skill can't run on half its joints: everything off
          pending_ = std::make_unique<MonitorSource>();
        } else if (OperatorSource* op = operator_source(source_->name() == "hold")) {
          op->release(c.mask);
        }
        break;
      }
      if (safety_.latched() & kFlagTorqueOff) {
        ab.publish(Alert::make(AlertType::Log, Severity::Warning, "control", "operator: torque off latched, clear faults"));
        break;
      }
      if (!source_->operator_may_take_over() || (pending_ && !pending_->operator_may_take_over())) {
        ab.publish(Alert::make(AlertType::Log, Severity::Warning, "control", "operator motion refused: a skill is active"));
        break;
      }
      if (c.kind == Command::Kind::OperatorHold) {
        pending_ = std::make_unique<OperatorSource>();
        break;
      }
      OperatorSource* op = operator_source(true);
      const JohnnyState& s = robot_.state().current();
      std::uint32_t m = c.mask;
      for (int j = 0; j < kNumJoints; ++j)
        if (!s.enabled[j]) m &= ~(1u << j);
      if (c.kind == Command::Kind::OperatorJoints) {
        if (c.torque_on) torque_on_at_present(m);
        op->set(m, c.q);
      } else {  // torque on: hold where they are
        torque_on_at_present(m);
        op->set(m, s.q);
      }
      break;
    }
  }
}

OperatorSource* ControlLoop::operator_source(bool create) {
  if (auto* p = dynamic_cast<OperatorSource*>(pending_.get())) return p;
  if (!pending_)
    if (auto* p = dynamic_cast<OperatorSource*>(source_.get())) return p;
  if (!create) return nullptr;
  pending_ = std::make_unique<OperatorSource>();
  return static_cast<OperatorSource*>(pending_.get());
}

void ControlLoop::torque_on_at_present(std::uint32_t mask) {
  // goal = present position first, then torque on: the servo must not jump to an old goal register
  const JohnnyState& s = robot_.state().current();
  JointMask m{};
  bool any = false;
  for (int j = 0; j < kNumJoints; ++j)
    if ((mask >> j) & 1u && s.online[j] && !s.torque[j]) {
      robot_.joint(j).setTarget(s.q[j]);
      m[j] = any = true;
    }
  if (!any) return;
  JointBus& jb = robot_.jointBus();
  jb.writeTargets(m);
  jb.setTorque(true, m);
}

bool ControlLoop::acquire_bus(int timeout_ms, std::string* why) {
  int expect = kLeaseIdle;
  if (!lease_.compare_exchange_strong(expect, kLeaseRequested)) {
    if (why) *why = "bus service window already in use";
    return false;
  }
  const Nanos deadline = now_ns() + static_cast<Nanos>(timeout_ms) * 1'000'000;
  for (;;) {
    int l = lease_.load(std::memory_order_acquire);
    if (l == kLeaseGranted) return true;
    if (l == kLeaseDenied) {
      if (why) *why = lease_why_.data();
      lease_.store(kLeaseIdle, std::memory_order_release);
      return false;
    }
    if (now_ns() > deadline) {
      expect = kLeaseRequested;
      if (lease_.compare_exchange_strong(expect, kLeaseIdle)) {
        if (why) *why = "control loop not answering (not running?)";
        return false;
      }
      continue;  // granted / denied just now
    }
    sleep_until_ns(now_ns() + 1'000'000);
  }
}

void ControlLoop::release_bus(unsigned flags) {
  lease_done_flags_.fetch_or(flags, std::memory_order_relaxed);
  lease_released_.store(true, std::memory_order_relaxed);
  lease_.store(kLeaseIdle, std::memory_order_release);
}

bool ControlLoop::service_tick() {
  int l = lease_.load(std::memory_order_acquire);
  if (l == kLeaseRequested) {
    const bool busy = !source_->operator_may_take_over() || (pending_ && !pending_->operator_may_take_over());
    if (busy) {
      std::snprintf(lease_why_.data(), lease_why_.size(), "refused: %.40s is active (stop it first)",
                    std::string(source_->name()).c_str());
      lease_.store(kLeaseDenied, std::memory_order_release);
      return false;
    }
    lease_.store(kLeaseGranted, std::memory_order_release);
    l = kLeaseGranted;
  }
  if (l == kLeaseGranted) {
    paused_ticks_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  if (lease_released_.exchange(false, std::memory_order_acquire)) {
    const unsigned f = lease_done_flags_.exchange(0, std::memory_order_relaxed);
    if (f & kLeaseRecalibrated) safety_.set_base_limits(robot_.config());
    if (f & (kLeaseMoved | kLeaseRecalibrated)) {
      if (source_->name() == "monitor") {
        try {
          robot_.jointBus().prepareForControl();
        } catch (const std::exception&) {
        }
      } else if (!pending_ && source_->operator_may_take_over()) {
        pending_ = std::make_unique<OperatorSource>();  // re-sync the held pose to what the servos read now
      }
    }
  }
  return false;
}

void ControlLoop::tick() {
  if (service_tick()) return;  // Studio owns the bus between ticks: nothing runs
  const Nanos t0 = now_ns();
  if (last_tick_t_) last_period_us_ = static_cast<float>(ns_to_us(t0 - last_tick_t_));
  last_tick_t_ = t0;
  ++tick_;
  ctx_.tick = tick_;
  ctx_.t0 = t0;
  ctx_.bus_ok = true;
  ctx_.fresh = 0;
  ctx_.torque_cut = false;
  ctx_.read_us = ctx_.compute_us = ctx_.write_us = ctx_.slow_us = 0;
  pipeline_.run(ctx_, tick_);
  prev_flags_ = ctx_.safety.flags;
  prev_tilt_ = ctx_.safety.tilt_deg;
  tick_hist_.record(now_ns() - t0);
  housekeeping();
}

void ControlLoop::housekeeping() {
  AlertBus& ab = robot_.alerts();
  if (ctx_.torque_cut)
    ab.publish(Alert::make(AlertType::TorqueOff, Severity::Critical, "safety", flags_to_string(ctx_.safety.flags)));
  if (overrun_edge_.update(rate_.consecutive_overruns() >= static_cast<std::uint64_t>(opt_.overrun_alert_after)) ==
      EdgeTrigger::Edge::Rising)
    ab.publish(Alert::make(AlertType::Overrun, Severity::Warning, "control", "control loop overruns",
                           static_cast<double>(rate_.overruns())));
  JointBus& jb = robot_.jointBus();
  no_reply_ticks_ = (!ctx_.bus_ok || (ctx_.fresh == 0 && !jb.enabled().empty())) ? no_reply_ticks_ + 1 : 0;
  switch (bus_lost_edge_.update(no_reply_ticks_ >= opt_.bus_lost_after)) {
    case EdgeTrigger::Edge::Rising:
      ab.publish(Alert::make(AlertType::BusLost, Severity::Critical, "bus", ctx_.bus_ok ? "no servo answers" : "port error"));
      break;
    case EdgeTrigger::Edge::Falling: ab.publish(Alert::make(AlertType::BusRecovered, Severity::Info, "bus", "servos answering")); break;
    default: break;
  }
  if (tick_ % static_cast<std::uint64_t>(opt_.stats_every) == 0 || tick_ == 50) {  // + an early first snapshot
    pipeline_.publish_stats(tick_hist_, rate_);
    double budget_us = 1e6 / opt_.hz;
    bool risk = tick_hist_.percentile_us(0.99) > opt_.overrun_risk_fraction * budget_us;
    if (overrun_risk_edge_.update(risk) == EdgeTrigger::Edge::Rising) {
      std::string txt = "p99 tick over budget; heaviest: " + pipeline_.heaviest_optional();
      ab.publish(Alert::make(AlertType::OverrunRisk, Severity::Warning, "control", txt,
                             tick_hist_.percentile_us(0.99)));
    }
    tick_hist_.reset();
  }
}

void ControlLoop::run(const std::atomic<bool>& stop, double max_seconds) {
  setup_realtime_thread(opt_.rt_priority, opt_.cpu);
  const Nanos t_start = now_ns();
  while (!stop.load(std::memory_order_relaxed)) {
    rate_.wait();
    tick();
    if (max_seconds > 0 && ns_to_s(now_ns() - t_start) >= max_seconds) break;
  }
  pipeline_.publish_stats(tick_hist_, rate_);
}

}  // namespace johnny
