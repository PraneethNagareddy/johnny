"""Evaluate / film the squat skill (run from rl/):
    python squat_report.py --run runs/squat_v1 [--model zip --stats pkl] [--video squat.mp4]
    mjpython squat_report.py --run runs/squat_v1 --render

Script: stand 1.5 s, then for each depth in --depths: squat (move + hold 2 s), stand up (move + hold 2 s).
Reports per depth: lowest COM (fraction of rest height h0), knee reached vs reference, max torso tilt, steps with a foot
lifted, max fore-aft COM offset from the feet, mechanical energy per squat cycle (J), mean |tau|, falls.
"""
import sys, json, time, argparse, numpy as np, mujoco
sys.path.insert(0, ".")
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from squat_env import SquatEnv

p = argparse.ArgumentParser()
p.add_argument("--run", required=True); p.add_argument("--model"); p.add_argument("--stats")
p.add_argument("--depths", default="0.5,1.0,0.75,1.0"); p.add_argument("--video"); p.add_argument("--render", action="store_true")
p.add_argument("--noise", action="store_true", help="keep observation noise + randomisation on")
a = p.parse_args()
kw = json.load(open(f"{a.run}/config.json"))
kw.update(episode_s=1000.0)
if not a.noise:
    kw.update(obs_noise=False)
env = SquatEnv(**kw); m, d = env.model, env.data
vn = VecNormalize.load(a.stats or f"{a.run}/vecnormalize.pkl", DummyVecEnv([lambda: env])); vn.training = vn.norm_reward = False
model = PPO.load(a.model or f"{a.run}/final_model.zip", device="cpu")
viewer = renderer = None
if a.render:
    from mujoco import viewer as mjviewer
    viewer = mjviewer.launch_passive(m, d)
elif a.video:
    renderer = mujoco.Renderer(m, height=480, width=640)
    cam = mujoco.MjvCamera(); mujoco.mjv_defaultFreeCamera(m, cam); cam.distance, cam.azimuth, cam.elevation = 0.8, 120, -10
frames = []
env.set_depth(0.0); obs = vn.reset(); env.set_depth(0.0)


def run(seconds, S=None):
    global obs
    for t in range(int(seconds / env.control_dt)):
        act, _ = model.predict(obs, deterministic=True); obs, _, done, info = vn.step(act); i = info[0]
        if S is not None:
            S["com"] = min(S["com"], i["com_h"]); S["tilt"] = max(S["tilt"], i["tilt"]); S["up"] += i["foot_up"] > 0
            S["fa"] = max(S["fa"], abs(i["fore_aft"])); S["E"] += i["power"] * env.control_dt
            S["tau"].append(float(np.mean(np.abs(d.actuator_force)))); S["kerr"] = max(S["kerr"], abs(i["knee"] - i["knee_ref"]) if i["depth_ref"] > 0.95 * i["depth_cmd"] > 0 else 0)
            S["knee"] = max(S["knee"], i["knee"])
        if done[0]:
            if S is not None: S["fell"] += 1
            return False
        if viewer is not None:
            if not viewer.is_running(): sys.exit()
            viewer.sync(); time.sleep(env.control_dt)
        elif renderer is not None and t % 2 == 0:
            cam.lookat[:] = d.subtree_com[env.base]; renderer.update_scene(d, camera=cam); frames.append(renderer.render().copy())
    return True


run(1.5)
for c in [float(x) for x in a.depths.split(",")]:
    S = dict(com=9, tilt=0, up=0, fa=0, E=0.0, tau=[], kerr=0, knee=0, fell=0)
    env.set_depth(c); ok = run(env.move_s + 2.0, S)
    env.set_depth(0.0); ok = ok and run(env.move_s + 2.0, S)
    print(f"depth {c:.2f}: lowest COM {S['com']:.2f} h0 | knee max {np.degrees(S['knee']):.0f} deg (ref {np.degrees(env.knee_max * c):.0f})"
          f" | max tilt {np.degrees(S['tilt']):.1f} deg | foot-up steps {S['up']} | max COM fore-aft {100 * S['fa']:.1f} cm"
          f" | energy {S['E']:.1f} J/cycle, mean|tau| {np.mean(S['tau']):.2f} Nm | fell {S['fell']}", flush=True)
    if not ok:
        break
if renderer is not None and frames:
    import imageio
    imageio.mimsave(a.video, frames, fps=25); print("wrote", a.video)
