// Golden replay of johnny-rl policy exports (policy.json + weights.bin + golden.jsonl). Pass at max|diff| < 1e-5,
// the same tolerance as rl/verify_export.py. Skipped when the exports are not on this machine.
#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

#include "policy/policy.h"

using namespace johnny;
using namespace johnny::policy;
using nlohmann::json;

namespace {
constexpr double kTol = 1e-5;
const std::string kExports = JOHNNY_RL_EXPORTS;

std::vector<json> rows(const std::string& dir) {
  std::vector<json> out;
  std::ifstream f(dir + "/golden.jsonl");
  for (std::string line; std::getline(f, line);)
    if (!line.empty()) out.push_back(json::parse(line));
  return out;
}
JointVec jv(const json& a) {
  JointVec v{};
  for (int i = 0; i < kNumJoints; ++i) v[i] = a.at(i);
  return v;
}
template <typename A, typename B>
double maxdiff(const A& a, const B& b, std::size_t n) {
  double m = 0;
  for (std::size_t i = 0; i < n; ++i) m = std::max(m, std::abs(static_cast<double>(a[i]) - b[i].template get<double>()));
  return m;
}
SquatState squat_of(const json& s) {
  return {s.at("depth_cmd"), s.at("depth_ref"), s.at("depth_from"), s.at("move_t")};
}
OneLegState oneleg_of(const json& s) { return {s.at("cmd_side"), s.at("side"), s.at("p")}; }

/// Sensor inputs that reproduce a golden obs row (inverse of the obs builder for the sensor blocks).
PolicyInputs inputs_from_obs(const PolicyExport& ex, const std::vector<double>& o, double ref_yaw) {
  PolicyInputs in;
  for (const ObsBlock& b : ex.layout) {
    const double* p = o.data() + b.start;
    switch (b.kind) {
      case ObsBlock::Kind::GravityBase: for (int k = 0; k < 3; ++k) in.gravity_b[k] = p[k]; break;
      case ObsBlock::Kind::Gyro: for (int k = 0; k < 3; ++k) in.gyro_b[k] = p[k] / 0.25; break;
      case ObsBlock::Kind::JointPos: for (int j = 0; j < kNumJoints; ++j) in.q[j] = p[j] + ex.q_default[j]; break;
      case ObsBlock::Kind::JointVel: for (int j = 0; j < kNumJoints; ++j) in.dq[j] = p[j] / 0.05; break;
      case ObsBlock::Kind::HeadingErr: in.yaw = ref_yaw + p[0]; break;
      default: break;
    }
  }
  return in;
}

class Golden : public ::testing::TestWithParam<std::string> {
 protected:
  void SetUp() override {
    dir_ = kExports + "/" + GetParam();
    if (!std::filesystem::exists(dir_ + "/golden.jsonl")) GTEST_SKIP() << "no export at " << dir_;
  }
  std::string dir_;
};
}  // namespace

// Every stage on its own, with the state each golden row carries.
TEST_P(Golden, StagesMatch) {
  PolicyExport ex = PolicyExport::load(dir_);
  PolicyRuntime rt(ex);
  auto R = rows(dir_);
  ASSERT_FALSE(R.empty());
  double w_norm = 0, w_mean = 0, w_a = 0, w_af = 0, w_ref = 0, w_tgt = 0, w_skill = 0;
  std::vector<double> obs, on;
  JointVec mean{};
  for (const json& r : R) {
    obs = r.at("obs_raw").get<std::vector<double>>();
    rt.normalize(obs, on);
    w_norm = std::max(w_norm, maxdiff(on, r.at("obs_norm"), on.size()));
    rt.infer(on, mean);
    w_mean = std::max(w_mean, maxdiff(mean, r.at("action_mean"), kNumJoints));
    JointVec a{}, af{}, af_prev = jv(r.at("a_f_prev"));
    for (int j = 0; j < kNumJoints; ++j) {
      a[j] = std::clamp(mean[j], -1.0, 1.0);
      af[j] = ex.action_filter * a[j] + (1 - ex.action_filter) * af_prev[j];
    }
    w_a = std::max(w_a, maxdiff(a, r.at("a"), kNumJoints));
    w_af = std::max(w_af, maxdiff(af, r.at("a_f"), kNumJoints));
    JointVec ref{};
    if (ex.skill == SkillKind::Squat) {
      SquatState s = squat_of(r.at("skill_state_prev"));
      ref = squat_step(ex.ref, ex.squat, s, ex.dt);
      SquatState want = squat_of(r.at("skill_state"));
      w_skill = std::max({w_skill, std::abs(s.depth_ref - want.depth_ref), std::abs(s.move_t - want.move_t)});
    } else if (ex.skill == SkillKind::OneLeg) {
      OneLegState s = oneleg_of(r.at("skill_state_prev"));
      ref = oneleg_step(ex.ref, ex.oneleg, s, ex.dt);
      OneLegState want = oneleg_of(r.at("skill_state"));
      w_skill = std::max({w_skill, std::abs(s.p - want.p), std::abs(double(s.side - want.side))});
    } else {
      auto c = r.at("cmd");
      ref = ref_offsets(ex.ref, r.at("phase"), {c[0], c[1], c[2]}, r.at("standing"));
    }
    w_ref = std::max(w_ref, maxdiff(ref, r.at("ref_offsets"), kNumJoints));
    JointVec prev = jv(r.at("q_target_prev")), tgt{};
    double md = ex.max_ctrl_speed * ex.dt;
    for (int j = 0; j < kNumJoints; ++j)
      tgt[j] = std::clamp(std::clamp(ex.q_default[j] + ref[j] + ex.action_scale[j] * af[j], prev[j] - md, prev[j] + md),
                          ex.ctrl_lo[j], ex.ctrl_hi[j]);
    w_tgt = std::max(w_tgt, maxdiff(tgt, r.at("q_target"), kNumJoints));
  }
  RecordProperty("max_action_mean_diff", std::to_string(w_mean));
  std::printf("  [%s] %zu rows  obs_norm %.1e  action_mean %.1e  a %.1e  a_f %.1e  ref %.1e  q_target %.1e  skill %.1e\n",
              GetParam().c_str(), R.size(), w_norm, w_mean, w_a, w_af, w_ref, w_tgt, w_skill);
  EXPECT_LT(w_norm, kTol);
  EXPECT_LT(w_mean, kTol);
  EXPECT_LT(w_a, kTol);
  EXPECT_LT(w_af, kTol);
  EXPECT_LT(w_ref, kTol);
  EXPECT_LT(w_tgt, kTol);
  EXPECT_LT(w_skill, kTol);
}

// The runtime carries its own state across the whole episode (phase, a_f, prev_action, q_target_prev, ref_yaw,
// skill state, command changes): only the sensor readings come from the golden file.
TEST_P(Golden, ClosedLoopReplay) {
  PolicyExport ex = PolicyExport::load(dir_);
  PolicyRuntime rt(ex);
  auto R = rows(dir_);
  rt.reset(0.0);
  double w_obs = 0, w_tgt = 0;
  std::vector<double> built;
  for (const json& r : R) {
    if (ex.skill == SkillKind::Squat) {
      rt.set_command({r.at("skill_state_prev").at("depth_cmd").get<double>(), 0, 0});
    } else if (ex.skill == SkillKind::OneLeg) {
      rt.set_command({r.at("skill_state_prev").at("cmd_side").get<double>(), 0, 0});
    } else {
      auto c = r.at("cmd");
      rt.set_command({c[0], c[1], c[2]});
    }
    auto obs = r.at("obs_raw").get<std::vector<double>>();
    PolicyInputs in = inputs_from_obs(ex, obs, rt.ref_yaw());
    rt.build_obs(in, built);
    w_obs = std::max(w_obs, maxdiff(built, r.at("obs_raw"), built.size()));
    const JointVec& tgt = rt.step(in);
    w_tgt = std::max(w_tgt, maxdiff(tgt, r.at("q_target"), kNumJoints));
  }
  std::printf("  [%s] closed loop: obs %.1e  q_target %.1e\n", GetParam().c_str(), w_obs, w_tgt);
  EXPECT_LT(w_obs, kTol);
  EXPECT_LT(w_tgt, kTol);
}

TEST_P(Golden, StepTiming) {
  PolicyExport ex = PolicyExport::load(dir_);
  PolicyRuntime rt(ex);
  PolicyInputs in;
  rt.set_command({0.1, 0, 0});
  for (int i = 0; i < 50; ++i) rt.step(in);  // warm up
  const int n = 500;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < n; ++i) rt.step(in);
  double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
  std::printf("  [%s] step %.1f us (this machine)\n", GetParam().c_str(), us);
  EXPECT_LT(us, 2000.0);
}

INSTANTIATE_TEST_SUITE_P(Exports, Golden, ::testing::Values("omni_e1t", "run_e1b", "squat_e1", "squat_e1c", "oneleg_e1"));

TEST(RefGait, StandingIsArmsDownOnly) {
  RefGait g;
  g.arm_pitch = {4, 1};
  JointVec q = ref_offsets(g, 0.3, {0.2, 0, 0}, true);
  EXPECT_DOUBLE_EQ(q[4], 1.4);
  EXPECT_DOUBLE_EQ(q[1], -1.4);
  for (int j = 0; j < kNumJoints; ++j)
    if (j != 4 && j != 1) EXPECT_DOUBLE_EQ(q[j], 0.0);
}

TEST(Policy, MinJerk) {
  EXPECT_DOUBLE_EQ(minjerk(0), 0);
  EXPECT_DOUBLE_EQ(minjerk(1), 1);
  EXPECT_DOUBLE_EQ(minjerk(0.5), 0.5);
  EXPECT_DOUBLE_EQ(minjerk(2), 1);
}

// ---- get-up (getup3_e1): keyframe reference + residual policy
namespace {
GetUpState getup_of(const json& s) {
  GetUpState g;
  g.t = s.at("t");
  g.face_up = s.at("face_up");
  g.tries = s.at("tries");
  g.T_script = s.at("T_script");
  g.q0 = jv(s.at("q0"));
  return g;
}
}  // namespace

TEST(GetUpGolden, StagesAndClosedLoopMatch) {
  const std::string dir = kExports + "/getup3_e1";
  if (!std::filesystem::exists(dir + "/policy.json")) GTEST_SKIP() << "no getup export";
  PolicyExport ex = PolicyExport::load(dir);
  ASSERT_EQ(ex.skill, SkillKind::GetUp);
  ASSERT_EQ(ex.obs_dim, 80);
  auto R = rows(dir);
  ASSERT_FALSE(R.empty());
  // (1) per-row stages with injected state
  PolicyRuntime rt(ex);
  double w_obs = 0, w_norm = 0, w_mean = 0, w_af = 0, w_ref = 0, w_tgt = 0, w_t = 0;
  for (const json& r : R) {
    std::vector<double> o = r.at("obs_raw").get<std::vector<double>>();
    JointVec prev_a{};
    for (int j = 0; j < kNumJoints; ++j) prev_a[j] = o[42 + j];
    rt.set_state(jv(r.at("a_f_prev")), jv(r.at("q_target_prev")), prev_a, 0.0);
    rt.set_getup_state(getup_of(r.at("skill_state_prev")));
    rt.step(inputs_from_obs(ex, o, 0.0));
    const PolicyTrace& t = rt.trace();
    w_obs = std::max(w_obs, maxdiff(t.obs_raw, r.at("obs_raw"), 80));
    w_norm = std::max(w_norm, maxdiff(t.obs_norm, r.at("obs_norm"), 80));
    w_mean = std::max(w_mean, maxdiff(t.action_mean, r.at("action_mean"), 18));
    w_af = std::max(w_af, maxdiff(t.a_f, r.at("a_f"), 18));
    w_ref = std::max(w_ref, maxdiff(t.ref, r.at("ref_offsets"), 18));
    w_tgt = std::max(w_tgt, maxdiff(t.q_target, r.at("q_target"), 18));
    if (r.at("skill_state").at("tries") == r.at("skill_state_prev").at("tries"))  // retries are the skill's job
      w_t = std::max(w_t, std::abs(rt.getup_state().t - r.at("skill_state").at("t").get<double>()));
  }
  std::printf("  [getup3_e1] %zu rows  obs %.1e  obs_norm %.1e  action_mean %.1e  a_f %.1e  ref %.1e  q_target %.1e\n",
              R.size(), w_obs, w_norm, w_mean, w_af, w_ref, w_tgt);
  EXPECT_LT(w_obs, kTol);
  EXPECT_LT(w_norm, kTol);
  EXPECT_LT(w_mean, kTol);
  EXPECT_LT(w_af, kTol);
  EXPECT_LT(w_ref, kTol);
  EXPECT_LT(w_tgt, kTol);
  EXPECT_LT(w_t, 1e-9);

  // (2) closed loop per episode: begin_getup from the episode's q0 + first gravity, then own state throughout.
  // A retry (skill_state.tries increments) is decided by the skill from COM / standing (sim truth here): apply it
  // like GetUpSkill does, re-detecting the face from the next row's gravity, and check the chest rule's choice.
  double w_cl = 0, w_q0 = 0;
  int retries = 0;
  std::string ep;
  PolicyRuntime cl(ex);
  bool retry_pending = false;
  for (std::size_t i = 0; i < R.size(); ++i) {
    const json& r = R[i];
    std::vector<double> o = r.at("obs_raw").get<std::vector<double>>();
    const json& sp = r.at("skill_state_prev");
    if (r.at("episode") != ep) {
      ep = r.at("episode");
      cl.reset(0.0);
      cl.set_state(JointVec{}, jv(r.at("q_target_prev")), JointVec{}, 0.0);
      cl.begin_getup(jv(sp.at("q0")), Vec3{o[0], o[1], o[2]});
      EXPECT_EQ(cl.getup_state().face_up, sp.at("face_up").get<bool>()) << ep;  // the face-up rule
      EXPECT_NEAR(cl.getup_state().T_script, sp.at("T_script").get<double>(), 1e-12) << ep;
      retry_pending = false;
    } else if (retry_pending) {
      JointVec q{};
      PolicyInputs in = inputs_from_obs(ex, o, 0.0);
      q = in.q;  // the current joint pose = the new q0
      GetUpState g = cl.getup_state();
      g.tries += 1;
      cl.set_getup_state(g);
      cl.begin_getup(q, in.gravity_b);
      EXPECT_EQ(cl.getup_state().face_up, sp.at("face_up").get<bool>()) << ep << " retry at row " << i;
      EXPECT_EQ(cl.getup_state().tries, sp.at("tries").get<int>());
      for (int j = 0; j < kNumJoints; ++j) w_q0 = std::max(w_q0, std::abs(q[j] - sp.at("q0").at(j).get<double>()));
      retry_pending = false;
      ++retries;
    }
    cl.step(inputs_from_obs(ex, o, 0.0));
    w_cl = std::max(w_cl, maxdiff(cl.trace().q_target, r.at("q_target"), 18));
    retry_pending = r.at("skill_state").at("tries") != sp.at("tries");
  }
  std::printf("  [getup3_e1] %d retries replayed, q0 %.1e\n", retries, w_q0);
  EXPECT_EQ(retries, 4);
  EXPECT_LT(w_q0, 1e-6);
  std::printf("  [getup3_e1] closed loop q_target %.1e\n", w_cl);
  EXPECT_LT(w_cl, kTol);
}
