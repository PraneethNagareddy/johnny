"""Smallest left/right foot+ankle gap (mm, mj_geomDistance on convex hulls) per command for one policy. Run from rl/."""
import sys, json, numpy as np, mujoco
sys.path.insert(0, ".")
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from walk_env import WalkEnv
run = sys.argv[1]; cmds = {"fwd": (0.15, 0, 0), "fast": (0.35, 0, 0), "back": (-0.12, 0, 0), "spinL": (0, 0, 0.6), "spinR": (0, 0, -0.6),
                          "arcL": (0.15, 0, 0.4), "arcR": (0.15, 0, -0.4), "sideL": (0, 0.08, 0), "sideR": (0, -0.08, 0)}
use = sys.argv[2].split(",")
kw = json.load(open(f"runs/{run}/config.json")); kw.update(max_push_bw=0.0, obs_noise=False, cmd_mix=None, episode_s=1000.0)
for c in use:
    e = WalkEnv(**kw); m, d = e.model, e.data
    G = {s: [g for g in range(m.ngeom) if any(k in m.body(m.geom_bodyid[g]).name.lower() for k in (f"{s}_foot", f"{s}-ankle", f"{s}_ankle"))] for s in ("left", "right")}
    vn = VecNormalize.load(f"runs/{run}/vecnormalize.pkl", DummyVecEnv([lambda: e])); vn.training = vn.norm_reward = False
    model = PPO.load(f"runs/{run}/final_model.zip", device="cpu"); vn.seed(1); obs = vn.reset(); e.set_command(*cmds[c])
    gaps = []
    for t in range(int(8 / e.control_dt)):
        obs, _, done, _ = vn.step(model.predict(obs, deterministic=True)[0])
        if done[0]: break
        if t % 2 or t < 50: continue
        gaps.append(min(mujoco.mj_geomDistance(m, d, a, b, 0.05, None) for a in G["left"] for b in G["right"]))
    g = np.array(gaps) * 1000
    print(f"{run} {c:6s}: min gap {g.min():5.1f} mm | 5th pct {np.percentile(g, 5):5.1f} mm | median {np.median(g):5.1f} mm")
