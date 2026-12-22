"""Per-skill report for a command-conditioned walking policy (run from rl/):
    python motion_report.py --run runs/omni_v1 --model runs/omni_v1/final_model.zip --stats runs/omni_v1/vecnormalize.pkl
    python motion_report.py --run runs/run_v1 ... --cmds "0.2,0,0;0.3,0,0"

For every command (vx m/s, vy m/s, yaw rad/s) it runs a few deterministic episodes (no pushes, no obs noise) and reports:
  speed / yaw rate achieved, falls, same-foot stride, steps/s, L/R alternation, single/double support, flight,
  arm swing (peak-to-peak arm-roll), mechanical power  P = sum_j |tau_j * qdot_j|  and energy per metre (J/m) or per
  radian turned (J/rad), plus mean |tau| over all 18 servos.
"""
import sys, json, argparse, numpy as np
sys.path.insert(0, ".")
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from walk_env import WalkEnv

DEFAULT = "0.15,0,0;-0.1,0,0;0,0,0.5;0,0,-0.5;0.15,0,0.4;0.15,0,-0.4;0,0,0"
p = argparse.ArgumentParser()
p.add_argument("--run"); p.add_argument("--model"); p.add_argument("--stats")
p.add_argument("--cmds", default=DEFAULT, help="';'-separated vx,vy,yaw commands")
p.add_argument("--seconds", type=float, default=10); p.add_argument("--episodes", type=int, default=2)
a = p.parse_args()
kw = json.load(open(f"{a.run}/config.json")); kw = kw.get("env_kwargs", kw)
kw.update(max_push_bw=0.0, obs_noise=False, cmd_mix=None)
env = WalkEnv(**kw); m, d = env.model, env.data
vn = VecNormalize.load(a.stats, DummyVecEnv([lambda: env])); vn.training = vn.norm_reward = False
model = PPO.load(a.model, device="cpu")
roll = env._jarm["roll"]; pitch = env._jarm["pitch"]

for cs in a.cmds.split(";"):
    cmd = [float(x) for x in cs.split(",")]
    S = dict(n=0, flight=0, double=0, single=0, falls=0, strides=[], steps=0, alt_ok=0, alt_n=0, E=0.0, tau=0.0,
             dist=[], dyaw=[], vx=[], yr=[], arm=[], pdev=[])
    for ep in range(a.episodes):
        env.set_command(*cmd); obs = vn.reset(); env.set_command(*cmd); env._sample_command()
        prev = [True, True]; last_td = [None, None]; last_foot = None; arm_q = []
        _, f, _ = env._heading(); yaw_prev = np.arctan2(f[1], f[0]); yaw_sum = 0.0; x0 = None
        for t in range(int(a.seconds / env.control_dt)):
            act, _ = model.predict(obs, deterministic=True); obs, _, done, info = vn.step(act)
            if done[0]:
                S["falls"] += 1; break
            _, f, _ = env._heading(); y = np.arctan2(f[1], f[0])
            if t < 50:
                yaw_prev = y; continue                       # skip the first second
            if x0 is None:
                x0 = d.subtree_com[env.base][:2].copy(); t0 = t
            yaw_sum += (y - yaw_prev + np.pi) % (2 * np.pi) - np.pi; yaw_prev = y
            S["vx"].append(info[0]["vx"]); S["yr"].append(info[0]["yaw_rate"])
            down = [env._geom_bottom(g) < 0.004 for g in env.foot_geoms]
            S["n"] += 1; S["flight"] += not any(down); S["double"] += all(down); S["single"] += down[0] != down[1]
            tq = d.actuator_force; qd = d.qvel[env.dadr]
            S["E"] += float(np.sum(np.abs(tq * qd))) * env.control_dt; S["tau"] += float(np.mean(np.abs(tq)))
            arm_q.append(d.qpos[env.qadr][roll].copy())
            qp = d.qpos[env.qadr][pitch] - env.q_default[pitch]          # arms-out: |arm-pitch - hanging pose|
            S["pdev"].append(float(np.mean(np.abs(qp - np.array([env.ref_arm_down, -env.ref_arm_down])))))
            for i in range(2):
                if down[i] and not prev[i]:
                    pos = d.xipos[env.feet[i]][:2].copy()
                    if last_td[i] is not None:
                        S["strides"].append(float(np.linalg.norm(pos - last_td[i])))
                    last_td[i] = pos; S["steps"] += 1
                    if last_foot is not None:
                        S["alt_n"] += 1; S["alt_ok"] += last_foot != i
                    last_foot = i
            prev = down
        if x0 is not None:     # path length = integral of |heading-frame vx| (net displacement is wrong for arcs)
            S["dist"].append(float(np.sum(np.abs(S["vx"][-(t - t0):])) * env.control_dt)); S["dyaw"].append(abs(yaw_sum))
        if arm_q:
            q = np.array(arm_q); S["arm"].append(float(np.mean(np.ptp(q, axis=0))))
    n = max(1, S["n"]); T = n * env.control_dt
    dist, dyaw = sum(S["dist"]), sum(S["dyaw"])
    st = np.array(S["strides"]) if S["strides"] else np.zeros(1)
    per = f"{S['E'] / dist:.0f} J/m" if abs(cmd[0]) >= 0.03 and dist > 0.3 else (f"{S['E'] / dyaw:.0f} J/rad" if dyaw > 0.3 else "-")
    print(f"cmd vx {cmd[0]:+.2f} yaw {cmd[2]:+.2f} | vx {np.mean(S['vx']) if S['vx'] else 0:+.3f} m/s  yaw rate {np.mean(S['yr']) if S['yr'] else 0:+.2f} rad/s"
          f" | falls {S['falls']}/{a.episodes} | stride {100 * np.median(st):.1f} cm  steps/s {S['steps'] / T:.2f}"
          f"  alt {100 * S['alt_ok'] / max(1, S['alt_n']):.0f}% | single {100 * S['single'] / n:.0f}% double {100 * S['double'] / n:.0f}%"
          f" flight {100 * S['flight'] / n:.0f}% | arm swing {np.mean(S['arm']) if S['arm'] else 0:.2f} rad"
          f" out {np.degrees(np.mean(S['pdev'])) if S['pdev'] else 0:.0f}deg | power {S['E'] / T:.1f} W, {per}, mean|tau| {S['tau'] / n:.2f} Nm", flush=True)
