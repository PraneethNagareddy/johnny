"""Push + sidestep checks for omni policies (run from rl/). Prints per policy:
 push: standing / walking 0.15 m/s, push 0.15 s on the torso from front/back/left/right at 0.2/0.25/0.3 BW, 5 seeds each -> survived
 side: vy +-0.05/+-0.08 for 6 s -> measured vy, forward drift, yaw drift, falls, min foot gap
 regress: fwd 0.15, back -0.12, spin +-0.6, arc 0.15/0.4 -> falls, tracking"""
import sys, os, json, numpy as np
sys.path.insert(0, ".")
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from walk_env import WalkEnv
run = sys.argv[1]; what = sys.argv[2:]
kw = json.load(open(f"runs/{run}/config.json")); kw.update({"xml_path": os.environ["XMLV"]} if os.environ.get("XMLV") else {}); kw.update(max_push_bw=0.0, obs_noise=False, cmd_mix=None, episode_s=1000.0)
env = WalkEnv(**kw); vn = VecNormalize.load(f"runs/{run}/vecnormalize.pkl", DummyVecEnv([lambda: env])); vn.training = vn.norm_reward = False
model = PPO.load(f"runs/{run}/final_model.zip", device="cpu"); m, d = env.model, env.data; W = env.weight

def roll(cmd, secs, seed, push=None):
    vn.seed(seed); obs = vn.reset(); env.set_command(*cmd); fell = False; widths = []; logs = []
    c0 = d.subtree_com[env.base].copy(); R0 = d.xmat[env.base].reshape(3, 3); f0 = -R0[:, 1]; f0[2] = 0; f0 /= np.linalg.norm(f0); l0 = np.cross([0, 0, 1], f0)
    for t in range(int(secs / env.control_dt)):
        ts = t * env.control_dt; d.xfrc_applied[env.base] = 0
        if push and push[0] <= ts < push[0] + 0.15:
            R = d.xmat[env.base].reshape(3, 3); fw = -R[:, 1]; fw[2] = 0; fw /= np.linalg.norm(fw); lf = np.cross([0, 0, 1], fw)
            d.xfrc_applied[env.base, :3] = {"front": -fw, "back": fw, "left": -lf, "right": lf}[push[1]] * push[2] * W
        obs, _, done, info = vn.step(model.predict(obs, deterministic=True)[0])
        widths.append(env._stance_width()); logs.append((info[0]["vx"], info[0]["vy"], info[0]["yaw_rate"]))
        if done[0]:
            fell = bool(info[0].get("fell", True)); break
    d.xfrc_applied[:] = 0
    L = np.array(logs[len(logs) // 3:]) if len(logs) > 3 else np.zeros((1, 3))
    return fell, L.mean(0), min(widths)

if "push" in what:
    for mode, cmd, t0 in (("standing", (0, 0, 0), 1.0), ("walking", (0.15, 0, 0), 2.0)):
        for bw in (0.1, 0.15, 0.2, 0.25):
            per = {dr: sum(not roll(cmd, t0 + 3.0, s, (t0, dr, bw))[0] for s in range(5)) for dr in ("front", "back", "left", "right")}
            print(f"{run} push {mode:8s} {bw:.2f} BW ({bw*W*0.15:.2f} N s): survived {sum(per.values())}/20  {per}")
if "side" in what:
    for vy in (0.05, -0.05, 0.08, -0.08):
        res = [roll((0, vy, 0), 6, s) for s in range(5)]
        mv = np.mean([r[1] for r in res], 0)
        print(f"{run} side vy {vy:+.2f}: falls {sum(r[0] for r in res)}/5 | measured vy {mv[1]:+.3f} vx {mv[0]:+.3f} yaw {mv[2]:+.2f} | min foot gap {min(r[2] for r in res)*100:.1f} cm")
if "reg" in what:
    for cmd in ((0.15, 0, 0), (-0.12, 0, 0), (0, 0, 0.6), (0, 0, -0.6), (0.15, 0, 0.4), (0, 0, 0)):
        res = [roll(cmd, 6, s) for s in range(5)]
        mv = np.mean([r[1] for r in res], 0)
        print(f"{run} cmd {cmd}: falls {sum(r[0] for r in res)}/5 | measured vx {mv[0]:+.3f} vy {mv[1]:+.3f} yaw {mv[2]:+.2f}")
