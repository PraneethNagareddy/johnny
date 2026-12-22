"""Mid-gait policy hand-over test (johnny-core question): omni_e1t <-> run_e1b.

The sim state is copied between two WalkEnv instances (same XML), and the incoming policy's controller is
initialised as the C++ runtime would do it.
Modes:
  hot        a_f=0, prev_action=0, phase=0, target=current target, ref_yaw=current yaw   (johnny-core's current plan)
  hot_phase  as hot, but phase carried over (same cycle fraction; both gaits put the left foot down at phase 0)
  hot_keep   phase + a_f + prev_action carried over
  via_stand  outgoing policy commanded to stand for 1.5 s, then the incoming policy starts standing (phase 0)
Falls are counted for 4 s after the switch. Each trial switches at a random time.

  ../.mjvenv/bin/python eval_policy_switch.py --trials 20
"""
import argparse, json
import numpy as np
import mujoco
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from walk_env import WalkEnv


def load(run):
    kw = json.load(open(f"runs/{run}/config.json")); kw.update(obs_noise=False, max_push_bw=0.0)
    env = WalkEnv(**kw)
    vn = VecNormalize.load(f"runs/{run}/vecnormalize.pkl", DummyVecEnv([lambda: env])); vn.training = False
    return env, vn, PPO.load(f"runs/{run}/final_model.zip", device="cpu")


def act(P, obs):
    a, _ = P[2].predict(P[1].normalize_obs(obs[None]), deterministic=True)
    return a[0]


def handover(src, dst, mode, cmd):
    s, d = src.data, dst.data
    d.qpos[:] = s.qpos; d.qvel[:] = s.qvel; d.act[:] = s.act; d.time = s.time; d.ctrl[:] = s.ctrl
    mujoco.mj_forward(dst.model, d)
    dst.set_command(*cmd)
    dst.target = src.target.copy(); dst.prev_com = s.subtree_com[dst.base].copy()
    _, f, _ = dst._heading()
    dst.ref_yaw = float(np.arctan2(f[1], f[0])); dst.ref_pos = s.subtree_com[dst.base][:2].copy()
    dst.yaw_err = dst.cross_track = 0.0
    dst.steps = 0; dst.next_cmd_t = 1e9
    dst.a_filt = np.zeros(dst.nu); dst.prev_action = np.zeros(dst.nu); dst.prev_action2 = np.zeros(dst.nu)
    dst.phase = 0.0
    if mode in ("hot_phase", "hot_keep") and not dst.standing:
        dst.phase = src.phase
    if mode == "hot_keep":
        dst.a_filt = src.a_filt.copy(); dst.prev_action = src.prev_action.copy(); dst.prev_action2 = src.prev_action2.copy()
    return dst._obs()


def trial(A, B, cmdA, cmdB, mode, seed):
    rng = np.random.default_rng(seed)
    ea, eb = A[0], B[0]
    eb.reset(seed=seed); eb.push = None; eb.next_push_t = 1e9
    obs = ea.reset(seed=seed)[0]; ea.set_command(*cmdA); ea.next_cmd_t = 1e9; obs = ea._obs()
    T = 2.0 + rng.uniform(0, 1.0)
    for _ in range(int(T / 0.02)):
        obs, _, term, _, _ = ea.step(act(A, obs))
        if term:
            return None          # outgoing policy fell before the switch (shouldn't happen)
    if mode == "baseline":           # no switch: the outgoing policy just continues 4 s
        for _ in range(int(4.0 / 0.02)):
            obs, _, term, _, _ = ea.step(act(A, obs))
            if term:
                return True
        return False
    if mode.startswith("matched"):    # both at 0.2 m/s (edge of both training ranges), hot hand-over, then ramp
        ea.set_command(0.2, 0, 0); obs = ea._obs()
        for _ in range(int(1.5 / 0.02)):
            obs, _, term, _, _ = ea.step(act(A, obs))
            if term:
                return True
        obs = handover(ea, eb, "hot_phase" if mode == "matched_phase" else "hot", (0.2, 0, 0))
        for k in range(int(4.0 / 0.02)):
            if k == 50:
                eb.set_command(*cmdB); obs = eb._obs()
            obs, _, term, _, _ = eb.step(act(B, obs))
            if term:
                return True
        return False
    if mode == "via_stand":
        ea.set_command(0, 0, 0); obs = ea._obs()
        for _ in range(int(1.5 / 0.02)):
            obs, _, term, _, _ = ea.step(act(A, obs))
            if term:
                return True
        obs = handover(ea, eb, "hot", cmdB)    # incoming policy starts from standing with its command
    else:
        obs = handover(ea, eb, mode, cmdB)
    for _ in range(int(4.0 / 0.02)):
        obs, _, term, _, _ = eb.step(act(B, obs))
        if term:
            return True
    return False


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=20); a = ap.parse_args()
    W, R = load("omni_e1t"), load("run_e1b")
    for name, A, B, ca, cb in (("walk->run", W, R, (0.2, 0, 0), (0.3, 0, 0)), ("run->walk", R, W, (0.3, 0, 0), (0.15, 0, 0))):
        for mode in ("baseline", "hot", "hot_phase", "hot_keep", "matched", "matched_phase") + (("via_stand",) if A is W else ()):
            res = [trial(A, B, ca, cb, mode, s) for s in range(a.trials)]
            falls = sum(r is True for r in res); n = sum(r is not None for r in res)
            print(f"{name:10s} {mode:10s} falls {falls}/{n}")


if __name__ == "__main__":
    main()
