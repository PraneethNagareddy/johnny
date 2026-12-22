#pragma once
// SkillManager: the facade in front of all skills (ARCHITECTURE.md §9). It is the loop's TargetSource while skills
// run, and the only entry for Studio / planner / ROS 2 requests (via Command::Skill on the RT command queue).
//  * request(name, params) -> Accepted / Rejected(reasons) / Queued
//  * parallel only with disjoint ResourceSets; otherwise the active skills are asked to exit at a safe moment and
//    the request runs after them
//  * transition graph: when the posture doesn't allow the skill, plan the shortest chain of transition skills
//    (e.g. Sitting + walk -> stand_up -> walk) or reject
//  * alerts: FellDown -> abort + relax (GetUp offered); CriticalBattery -> safe_sit; leg ServoFault -> safe_sit
//  * a skill that finishes or fails hands its resources to Hold
// Threads: request()/step()/on_command() on the RT thread; alert callbacks only set atomic flags.
#include <atomic>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "alerts/alert_bus.h"
#include "core/seqlock.h"
#include "control/control_loop.h"
#include "skills/basic_skills.h"
#include "skills/policy_skill.h"

namespace johnny {

/// Thread-safe snapshot of the skill layer (Seqlock), for the GoalManager / Studio / ROS 2 (any thread).
struct SkillStatus {
  std::uint64_t seq = 0;
  std::uint32_t last_req_id = 0;
  std::uint8_t last_status = 1;        ///< SkillManager::Status of the last request
  bool last_clamped = false;
  std::array<char, 160> last_text{};  ///< Result::str()
  std::array<char, 48> active{};      ///< "walk", "getup+wave", "idle"
  std::array<char, 24> main{};
  bool main_settled = false;          ///< the main skill is doing its job (policy running / keyframe at its end)
  bool busy = false;                  ///< a plan or queue is pending
  std::array<double, 3> cmd{};        ///< the main policy's velocity command (vx, vy, yaw), 0 if not a policy
  std::uint32_t finished_seq = 0;     ///< increments whenever a skill finishes or fails
  std::array<char, 24> finished{};
  bool finished_ok = false;
  std::array<char, 64> finished_reason{};
};

class SkillManager final : public TargetSource {
 public:
  enum class Status : std::uint8_t { Accepted, Rejected, Queued };
  struct Result {
    Status status = Status::Rejected;
    Readiness why;
    std::vector<std::string> chain;  ///< skills that will run, in order (transitions first)
    bool clamped = false;            ///< params were clamped to the trained range
    std::string str() const;
  };

  explicit SkillManager(Robot& robot);
  ~SkillManager() override;

  /// Register a skill (before the loop runs). Names must be unique.
  Skill& add(std::unique_ptr<Skill> s);
  Skill* find(std::string_view name) const;
  std::vector<std::string> names() const;
  /// Register the standard set from a skills config (see config/skills.json): policy exports, keyframe files.
  std::vector<std::string> load_config(const std::string& path, const std::string& exports_dir);

  Result request(std::string_view name, const SkillParams& p = {});
  Result request(std::string_view name, const SkillParams& p, const JohnnyState& s);
  const Result& last_result() const { return last_; }
  SkillStatus status() const { return status_.load(); }  ///< any thread
  /// Names of the active skills, "a+b".
  std::string active() const;
  Skill* main() const { return main_; }  ///< the active skill holding the legs (or the only one)

  // TargetSource
  std::string_view name() const override;
  void enter(Robot& robot, const JohnnyState& s) override;
  void step(const JohnnyState& s, const Command& last_cmd, JointTargets& desired, JointMask& drive) override;
  void leave() override;
  void on_command(const Command& c) override;
  bool learned() const override;
  /// Overload mode / duration from the main skill; arms checked only if every arm-owning skill expects free arms.
  GuardProfile guard_profile() const override;
  bool limits(JointTargets& lo, JointTargets& hi) const override;
  std::uint32_t limits_version() const override;
  bool fall_detection() const override;
  double rate_limit_rad_s() const override { return main_ ? main_->rate_limit_rad_s() : 0; }
  /// Studio may take over only when nothing real runs: idle, Hold or Relax, no plan or queue pending (RT thread).
  bool operator_may_take_over() const override;

  void set_estop(std::function<void()> f) { ctx_.estop = std::move(f); }
  int velocity_timeout_ticks = 25;  ///< 0.5 s at 50 Hz
  double handover_v = 0.2;          ///< walk <-> run matched speed (m/s)
  /// false (skills.json "allow_transition_chains": false, or johnny-core --no-chain): a request whose posture
  /// precondition doesn't hold right now is REJECTED instead of planning transitions (safe_sit -> getup -> walk).
  /// For hand-held / first tests: nothing runs that wasn't asked for. Alert reactions (relax, safe_sit) still run.
  bool allow_chains = true;

 private:
  struct Planned {
    Skill* skill;
    SkillParams params;
  };
  bool plan_chain(Posture from, const Skill& target, std::vector<Skill*>& chain) const;
  void start(Skill* s, const SkillParams& p, const JohnnyState& st, double hot_phase = -1);
  static bool hot_pair(const Skill* out, const Skill* in);
  void finish(Skill* s, const JohnnyState& st, bool to_hold);
  void abort_all(const JohnnyState& st);
  void handle_alert_flags(const JohnnyState& st);
  void publish(AlertType t, Severity sev, const std::string& text);
  ResourceSet busy() const;

  Robot& robot_;
  SkillContext ctx_;
  std::vector<std::unique_ptr<Skill>> skills_;
  HoldSkill* hold_ = nullptr;
  std::vector<Skill*> active_;   ///< disjoint resources
  std::deque<Planned> plan_;     ///< runs when the conflicting active skills have exited
  std::deque<Planned> queued_;   ///< waiting for a never-interruptible skill
  Skill* main_ = nullptr;
  Result last_;
  bool entered_ = false;
  JohnnyState last_state_{};
  std::uint64_t vel_tick_ = 0, tick_ = 0;
  bool vel_live_ = false;
  std::uint32_t req_id_ = 0;
  bool last_dirty_ = false;
  SkillStatus st_{};
  Seqlock<SkillStatus> status_;
  void publish_status();

  // alert reactions (set by the dispatcher thread, consumed in step)
  enum : std::uint32_t { kEvFell = 1, kEvCritical = 2, kEvLegFault = 4, kEvLegHot = 8 };
  std::atomic<std::uint32_t> events_{0};
  Subscription sub_fell_, sub_batt_, sub_fault_, sub_hot_;
};

}  // namespace johnny
