"""Squat policy check: exact-mesh self-contact (exports/collision model) + squat quality, in the normal sim
(self-collision OFF, as in deployment-equivalent eval, so contacts are not hidden by contact forces).

  ../.mjvenv/bin/python eval_squat_collision.py --run runs/squat_e1c [--model ... --stats ...]
"""
import argparse, json
import numpy as np
import mujoco
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from squat_env import SquatEnv

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--model"); ap.add_argument("--stats")
ap.add_argument("--seeds", type=int, default=5)
a = ap.parse_args()
kw = json.load(open(f"{a.run}/config.json")); kw.update(obs_noise=False, self_collision=False, arm_contact_w=0.0)
env = SquatEnv(**kw)
vn = VecNormalize.load(a.stats or f"{a.run}/vecnormalize.pkl", DummyVecEnv([lambda: env])); vn.training = False
model = PPO.load(a.model or f"{a.run}/final_model.zip", device="cpu")
cm = mujoco.MjModel.from_xml_path("exports/collision/johnny_collision.xml"); cd = mujoco.MjData(cm)
qa = np.array([cm.jnt_qposadr[mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in env.joint_names])

def contact_depth(q):
    cd.qpos[:] = cm.qpos0; cd.qpos[qa] = q; mujoco.mj_kinematics(cm, cd); mujoco.mj_collision(cm, cd)
    return min([c.dist for c in cd.contact[:cd.ncon]], default=None)

n = hits = falls = 0; worst = 0.0; knees = {1.0: [], 0.6: []}; tilt = []
for seed in range(a.seeds):
    env.set_depth(0.0); obs = env.reset(seed=seed)[0]
    for depth, s in [(0.0, 1.5), (1.0, 3.5), (0.0, 3.0), (0.6, 3.0), (0.0, 2.5)]:
        env.set_depth(depth); obs = env._obs()
        for k in range(int(s / 0.02)):
            act, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
            obs, _, term, _, info = env.step(act[0])
            q = env.data.qpos[env.qadr]; dd = contact_depth(q); n += 1; tilt.append(info["tilt"])
            if dd is not None:
                hits += 1; worst = min(worst, dd)
            if depth in knees and k == int(s / 0.02) - 1:
                knees[depth].append(info["knee"])
            if term:
                falls += 1; break
print(f"{a.model or a.run}: contact poses {hits}/{n} ({100*hits/n:.1f} %), worst depth {worst*1000:.1f} mm, falls {falls}, "
      f"knee @1.0 {np.mean(knees[1.0]):.2f} rad (ref 1.45), @0.6 {np.mean(knees[0.6]):.2f} (ref 0.87), "
      f"tilt max {np.degrees(max(tilt)):.1f} deg")
