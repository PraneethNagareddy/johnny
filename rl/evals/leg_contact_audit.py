"""Left-leg <-> right-leg contact audit for the e1 walking policies (run from rl/).
Walking trains with robot<->floor contacts only, so the feet can pass through each other. Replay each policy/command
and, every control step, copy the pose into a second model WITH self-collision; count contacts between a LEFT-leg
body and a RIGHT-leg body (convex hulls, as MuJoCo collides meshes), the deepest overlap and which parts touch.
    python evals/leg_contact_audit.py [run ...]"""
import sys, json, numpy as np, mujoco
from collections import Counter
sys.path.insert(0, ".")
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from walk_env import WalkEnv

CMDS = {"fwd": (0.15, 0, 0), "fast": (0.35, 0, 0), "back": (-0.12, 0, 0), "spinL": (0, 0, 0.6), "spinR": (0, 0, -0.6),
        "arcL": (0.15, 0, 0.4), "arcR": (0.15, 0, -0.4), "sideL": (0, 0.08, 0), "sideR": (0, -0.08, 0), "stand": (0, 0, 0)}
PLAN = {"run_e1b": ["fast"], "omni_e1t": ["fwd", "back", "spinL", "spinR", "arcL", "arcR", "sideL", "sideR"]}

def side_of(m, b):
    while b > 1:                                   # walk up to the child of base_link
        n = m.body(b).name.lower()
        if n.startswith("left") or "left" in n[:6]: return "L"
        if n.startswith("right") or "right" in n[:6]: return "R"
        b = m.body_parentid[b]
    return None

def short(m, g):
    return m.body(m.geom_bodyid[g]).name.replace("_1", "").replace("-", "_")

runs = sys.argv[1:] or list(PLAN)
for run in runs:
    kw = json.load(open(f"runs/{run}/config.json")); kw.update(max_push_bw=0.0, obs_noise=False, cmd_mix=None, episode_s=1000.0)
    for c in PLAN[run]:
        e = WalkEnv(**kw); e2 = WalkEnv(**dict(kw, self_collision=True)); m2, d2 = e2.model, e2.data
        side = {b: side_of(m2, b) for b in range(m2.nbody)}
        vn = VecNormalize.load(f"runs/{run}/vecnormalize.pkl", DummyVecEnv([lambda: e])); vn.training = vn.norm_reward = False
        model = PPO.load(f"runs/{run}/final_model.zip", device="cpu")
        vn.seed(1); obs = vn.reset(); e.set_command(*CMDS[c])
        n = hit = 0; depth = 0.0; pairs = Counter()
        for t in range(int(8 / e.control_dt)):
            obs, _, done, _ = vn.step(model.predict(obs, deterministic=True)[0])
            if done[0]: break
            if t < int(1 / e.control_dt): continue          # skip the first second (arms lowering, gait starting)
            d2.qpos[:] = e.data.qpos; mujoco.mj_forward(m2, d2); n += 1; h = False
            for k in range(d2.ncon):
                ct = d2.contact[k]; s1, s2 = side[m2.geom_bodyid[ct.geom1]], side[m2.geom_bodyid[ct.geom2]]
                if {s1, s2} == {"L", "R"}:
                    h = True; depth = max(depth, -ct.dist)
                    pairs[tuple(sorted((short(m2, ct.geom1), short(m2, ct.geom2))))] += 1
            hit += h
        top = "; ".join(f"{a} <-> {b} ({k})" for (a, b), k in pairs.most_common(3))
        print(f"{run:9s} {c:6s}: L/R leg contact on {100 * hit / max(n, 1):3.0f}% of steps, deepest {1000 * depth:4.1f} mm | {top}", flush=True)
