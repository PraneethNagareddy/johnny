"""Evaluate / film the one-leg balance policy (oneleg_env.py). Run from rl/:
    python oneleg_report.py --run runs/oneleg_v1 [--model zip --stats pkl] [--hold 6] [--video oneleg.mp4] [--zero] [--noise]
    mjpython oneleg_report.py --run runs/oneleg_v1 --render

Script: both feet 2 s -> LEFT leg (shift + lift + hold --hold s) -> both feet 3 s -> RIGHT leg (same) -> both feet 2 s.
Per side: longest time the free foot stayed off the floor, median clearance, COM sway (std of the COM-to-target error),
max torso tilt, mean mechanical power, falls. --zero = reference only (no policy) for comparison.
"""
import sys, json, time, argparse, numpy as np, mujoco
sys.path.insert(0, ".")
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from oneleg_env import OneLegEnv

p = argparse.ArgumentParser()
p.add_argument("--run", required=True); p.add_argument("--model"); p.add_argument("--stats")
p.add_argument("--hold", type=float, default=6.0); p.add_argument("--episodes", type=int, default=3)
p.add_argument("--video"); p.add_argument("--render", action="store_true"); p.add_argument("--zero", action="store_true")
p.add_argument("--noise", action="store_true", help="keep observation noise + friction randomisation on")
p.add_argument("--push-bw", type=float, default=0.0, help="random pushes during the test, x body weight (e.g. 0.1)")
a = p.parse_args()
kw = json.load(open(f"{a.run}/config.json")); kw.update(episode_s=1000.0, max_push_bw=a.push_bw)
if not a.noise:
    kw.update(obs_noise=False)
env = OneLegEnv(**kw); m, d = env.model, env.data
if a.push_bw > 0:
    env.set_push_scale(1.0)
vn = VecNormalize.load(a.stats or f"{a.run}/vecnormalize.pkl", DummyVecEnv([lambda: env])); vn.training = vn.norm_reward = False
model = None if a.zero else PPO.load(a.model or f"{a.run}/final_model.zip", device="cpu")
viewer = renderer = None
if a.render:
    from mujoco import viewer as mjviewer
    viewer = mjviewer.launch_passive(m, d)
elif a.video:
    renderer = mujoco.Renderer(m, 480, 640); cam = mujoco.MjvCamera(); mujoco.mjv_defaultFreeCamera(m, cam)
    cam.distance, cam.azimuth, cam.elevation = 0.8, 150, -10
frames = []
seg_t = env.shift_s + env.lift_s
plan = [(0, 2.0), (1, seg_t + a.hold), (0, 3.0), (-1, seg_t + a.hold), (0, 2.0)]
stats = {1: [], -1: []}
for ep in range(a.episodes):
    env.set_side(0); vn.seed(300 + ep); obs = vn.reset(); fell = False
    for side, secs in plan:
        env.set_side(side)
        up_run = best = 0; clear, err, tilt, P, touch = [], [], 0.0, [], []
        for t in range(int(secs / env.control_dt)):
            act = np.zeros((1, env.nu)) if model is None else model.predict(obs, deterministic=True)[0]
            obs, _, done, info = vn.step(act); i = info[0]
            if side:
                c = i["clear_r"] if side > 0 else i["clear_l"]
                free = i.get("free_touch", 0) == 0 and c > 0.004      # truly in the air: off the floor AND touching nothing
                up_run = up_run + 1 if free else 0; best = max(best, up_run)
                if i["l"] > 0.99:
                    touch.append(i.get("free_touch", 0) > 0)
                if i["l"] > 0.99:
                    clear.append(c); err.append(i["bal_err"]); tilt = max(tilt, i["tilt"]); P.append(i["power"])
            if viewer is not None:
                if not viewer.is_running(): sys.exit()
                viewer.sync(); time.sleep(env.control_dt)
            elif renderer is not None and ep == 0 and t % 2 == 0:
                cam.lookat[:] = d.subtree_com[env.base]; renderer.update_scene(d, camera=cam); frames.append(renderer.render().copy())
            if done[0]:
                fell = True; break
        if side:
            stats[side].append((best * env.control_dt, np.median(clear) if clear else 0, np.std(err) if err else 0,
                                tilt, np.mean(P) if P else 0, fell, np.mean(touch) if touch else 0))
        if fell:
            break
for side, rows in stats.items():
    if not rows:
        continue
    r = np.array(rows, dtype=float)
    print(f"{'LEFT ' if side > 0 else 'RIGHT'} leg: free foot truly in the air for {np.mean(r[:, 0]):.1f} s (of {a.hold:.0f} s hold + lift)"
          f" | clearance {100 * np.mean(r[:, 1]):.1f} cm | COM sway {1000 * np.mean(r[:, 2]):.1f} mm"
          f" | lifted leg touching other leg/floor {100 * np.mean(r[:, 6]):.0f}% | max tilt {np.degrees(np.max(r[:, 3])):.1f} deg | power {np.mean(r[:, 4]):.1f} W | falls {int(r[:, 5].sum())}/{len(r)}")
if renderer is not None and frames:
    import imageio; imageio.mimsave(a.video, frames, fps=25); print("wrote", a.video)
