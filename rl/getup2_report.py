"""Evaluate / film the residual get-up policy (getup2_env.py). Run from rl/:
    python getup2_report.py --run runs/getup2_v1 [--model zip --stats pkl] [--n 40] [--video getup.mp4] [--zero]
    mjpython getup2_report.py --run runs/getup2_v1 --render

Per start type (face-up / face-down): stood at the end (only feet on the floor, upright > 0.9, COM > 0.85 h0),
time when standing first held 1 s, peak joint speed, mean action jerk |a_t - 2a_{t-1} + a_{t-2}|, energy (J) per get-up.
--zero runs the scripted reference with zero residual (the open-loop baseline) for comparison.
"""
import sys, json, time, argparse, numpy as np, mujoco
sys.path.insert(0, ".")
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from getup2_env import GetUp2Env

p = argparse.ArgumentParser()
p.add_argument("--run", required=True); p.add_argument("--model"); p.add_argument("--stats")
p.add_argument("--n", type=int, default=40); p.add_argument("--video"); p.add_argument("--render", action="store_true")
p.add_argument("--zero", action="store_true"); p.add_argument("--retries", type=int, default=None); p.add_argument("--seed0", type=int, default=1000); p.add_argument("--side-p", type=float, default=None); p.add_argument("--xml"); p.add_argument("--servo-rand", type=float, default=None)
a = p.parse_args()
kw = json.load(open(f"{a.run}/config.json"))
kw.update({} if a.retries is None else {"retries": a.retries})
kw.update({} if a.side_p is None else {"side_p": a.side_p})
kw.update({} if a.servo_rand is None else {"servo_rand": a.servo_rand})
kw.update({} if a.xml is None else {"xml_path": a.xml})
env = GetUp2Env(**kw); m, d = env.model, env.data
vn = VecNormalize.load(a.stats or f"{a.run}/vecnormalize.pkl", DummyVecEnv([lambda: env])); vn.training = vn.norm_reward = False
model = None if a.zero else PPO.load(a.model or f"{a.run}/final_model.zip", device="cpu")
viewer = renderer = None
if a.render:
    from mujoco import viewer as mjviewer
    viewer = mjviewer.launch_passive(m, d)
elif a.video:
    renderer = mujoco.Renderer(m, 480, 640); cam = mujoco.MjvCamera(); mujoco.mjv_defaultFreeCamera(m, cam)
    cam.distance, cam.azimuth, cam.elevation = 0.9, 120, -15
frames = []
R = {k: [] for k in env.MODES}
for k in range(a.n):
    vn.seed(a.seed0 + k); obs = vn.reset(); start = env.start_mode
    acts, qmax, E, t_stand, run_st, st = [], 0.0, 0.0, None, 0, False
    t = 0
    while t < env.max_steps:
        act = np.zeros((1, env.nu)) if model is None else model.predict(obs, deterministic=True)[0]
        acts.append(act[0].copy())
        obs, _, done, info = vn.step(act); i = info[0]
        qmax = max(qmax, i["max_qd"]); E += i["power"] * env.control_dt
        run_st = run_st + 1 if i["standing"] else 0
        if run_st == 50 and t_stand is None:
            t_stand = (t - 49) * env.control_dt
        st = i["standing"]
        if viewer is not None:
            if not viewer.is_running(): sys.exit()
            viewer.sync(); time.sleep(env.control_dt)
        elif renderer is not None and k < 4 and t % 2 == 0:
            cam.lookat[:] = d.subtree_com[env.base]; renderer.update_scene(d, camera=cam); frames.append(renderer.render().copy())
        t += 1
        if done[0]:
            break
    A = np.array(acts); jerk = float(np.mean(np.abs(A[2:] - 2 * A[1:-1] + A[:-2]))) if len(A) > 2 else 0.0
    R[start].append((st, t_stand, qmax, jerk, E))
for mode, rows in R.items():
    if not rows:
        continue
    ok = [r for r in rows if r[0]]; ts = [r[1] for r in rows if r[1] is not None]
    print(f"{mode:7s}: stood {len(ok)}/{len(rows)} | time to stand (held 1 s) median {np.median(ts) if ts else float('nan'):.1f} s"
          f" | peak joint speed median {np.median([r[2] for r in rows]):.1f} rad/s | action jerk {np.mean([r[3] for r in rows]):.3f}"
          f" | energy {np.median([r[4] for r in rows]):.0f} J")
if renderer is not None and frames:
    import imageio; imageio.mimsave(a.video, frames, fps=25); print("wrote", a.video)
