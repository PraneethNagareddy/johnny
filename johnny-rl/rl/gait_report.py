"""Gait report for a walking policy (run from rl/):
    python gait_report.py --run runs/walk_v6 --model runs/walk_v6/ckpt/ppo_4000000_steps.zip --stats runs/walk_v6/ckpt/ppo_vecnormalize_4000000_steps.pkl --vx 0.15
"""
# Gait metrics for a walking policy at a fixed forward command: stride length, cadence, flight, clearance, alternation.
import sys, json, argparse, numpy as np, mujoco
sys.path.insert(0, ".")
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from walk_env import WalkEnv
p = argparse.ArgumentParser(); p.add_argument("--run"); p.add_argument("--model"); p.add_argument("--stats")
p.add_argument("--xml", default=None); p.add_argument("--vx", type=float, default=0.15); p.add_argument("--seconds", type=float, default=10); p.add_argument("--episodes", type=int, default=3)
a = p.parse_args()
kw = json.load(open(f"{a.run}/config.json")); kw = kw.get("env_kwargs", kw)
kw.update(max_push_bw=0.0, obs_noise=False)
if a.xml: kw["xml_path"] = a.xml          # evaluate on another model (e.g. johnny_e1.xml)
env = WalkEnv(**kw); m, d = env.model, env.data
vn = VecNormalize.load(a.stats, DummyVecEnv([lambda: env])); vn.training = vn.norm_reward = False
model = PPO.load(a.model, device="cpu")
def bottom(g):
    k = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
    return float(np.min(v @ d.geom_xmat[g].reshape(3, 3)[2]) + d.geom_xpos[g][2])
S = dict(strides=[], clear=[], flight=0, double=0, single=0, n=0, dist=[], falls=0, alt_ok=0, alt_n=0, step_t=[])
for ep in range(a.episodes):
    env.set_command(a.vx, 0.0, 0.0); obs = vn.reset(); env.set_command(a.vx, 0.0, 0.0)
    down_prev = [True, True]; last_td = [None, None]; last_foot = None; swing_max = [0.0, 0.0]; t_last = None
    x0 = d.subtree_com[env.base][:2].copy(); _, f, _ = env._heading(); fwd0 = f[:2].copy()
    for t in range(int(a.seconds / env.control_dt)):
        act, _ = model.predict(obs, deterministic=True); obs, _, done, info = vn.step(act)
        if done[0]: S["falls"] += 1; break
        if t < 50: continue                                    # skip the first second
        h = [bottom(g) for g in env.foot_geoms]; down = [z < 0.004 for z in h]
        S["n"] += 1; S["flight"] += not any(down); S["double"] += all(down); S["single"] += (down[0] != down[1])
        for i in range(2):
            if not down[i]: swing_max[i] = max(swing_max[i], h[i])
            if down[i] and not down_prev[i]:                   # touchdown
                pos = d.xipos[env.feet[i]][:2].copy()
                if last_td[i] is not None: S["strides"].append(float((pos - last_td[i]) @ fwd0))
                last_td[i] = pos; S["clear"].append(swing_max[i]); swing_max[i] = 0.0
                if last_foot is not None: S["alt_n"] += 1; S["alt_ok"] += (last_foot != i)
                if t_last is not None: S["step_t"].append((t - t_last) * env.control_dt)
                last_foot, t_last = i, t
        down_prev = down
    S["dist"].append(float((d.subtree_com[env.base][:2] - x0) @ fwd0))
st = np.array(S["strides"]); cl = np.array(S["clear"]) * 1000
print(f"cmd vx {a.vx} m/s | distance per {a.seconds:.0f}s episode: {np.round(S['dist'],2)} m | falls {S['falls']}/{a.episodes}")
print(f"stride length (same foot, fwd): median {100*np.median(st) if len(st) else 0:.1f} cm (IQR {100*np.percentile(st,25) if len(st) else 0:.1f}-{100*np.percentile(st,75) if len(st) else 0:.1f}) | n strides {len(st)}")
print(f"steps/s {len(S['step_t'])/(S['n']*env.control_dt):.2f} | swing clearance median {np.median(cl) if len(cl) else 0:.1f} mm | L/R alternation {100*S['alt_ok']/max(1,S['alt_n']):.0f}%")
print(f"time in flight (both feet up) {100*S['flight']/S['n']:.0f}% | double support {100*S['double']/S['n']:.0f}% | single support {100*S['single']/S['n']:.0f}%")
