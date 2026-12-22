"""Self-collision audit (run from rl/): walking/squat/one-leg policies were trained with self_collision=False (robot<->floor
contacts only). Replay a policy as trained and, every step, copy its pose into a second model WITH self-collision to count
robot<->robot contacts (which body pairs, how deep). Also checks the plain reference pose (zero action).

    python collision_audit.py
"""
import sys, json, numpy as np, mujoco
from collections import Counter
sys.path.insert(0, ".")
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

CASES = [  # name, env, run, zip, pkl, setup  (current robot, johnny_e1)
    ("oneleg_e1", "oneleg", "runs/oneleg_e1", None, None, None),
    ("squat_e1", "squat", "runs/squat_e1", None, None, None),
    ("omni_e1t fwd", "walk", "runs/omni_e1t", None, None, (0.15, 0, 0)),
    ("omni_e1t spin", "walk", "runs/omni_e1t", None, None, (0, 0, 0.6)),
    ("omni_e1t back", "walk", "runs/omni_e1t", None, None, (-0.15, 0, 0)),
    ("omni_e1t side", "walk", "runs/omni_e1t", None, None, (0, 0.08, 0)),
    ("run_e1b", "walk", "runs/run_e1b", None, None, (0.35, 0, 0)),
]


def build(kind, run, setup):
    kw = json.load(open(f"{run}/config.json")); kw = kw.get("env_kwargs", kw); kw.update(obs_noise=False)
    if kind == "walk":
        from walk_env import WalkEnv
        kw.update(max_push_bw=0.0, cmd_mix=None); e = WalkEnv(**kw); e.set_command(*setup)
    elif kind == "squat":
        from squat_env import SquatEnv
        e = SquatEnv(**kw)
    else:
        from oneleg_env import OneLegEnv
        kw.update(max_push_bw=0.0); e = OneLegEnv(**kw)
    kw2 = dict(kw); kw2["self_collision"] = True
    e2 = type(e)(**kw2)
    return e, e2


def body_name(m, g):
    return m.body(m.geom_bodyid[g]).name.replace("_rigid_bracket", "").replace("_move_bracket", "").replace("_1", "")


# rest pose check: standing still, arms down (reference only)
e, e2 = build("walk", "runs/omni_e1t", (0, 0, 0))
e.reset(seed=0); e2.data.qpos[:] = e.data.qpos; mujoco.mj_forward(e2.model, e2.data)
rest = [(body_name(e2.model, c.geom1), body_name(e2.model, c.geom2), round(-1000 * c.dist, 1)) for c in e2.data.contact[:e2.data.ncon]
        if e2.model.geom_type[c.geom1] != mujoco.mjtGeom.mjGEOM_PLANE and e2.model.geom_type[c.geom2] != mujoco.mjtGeom.mjGEOM_PLANE]
print("rest pose (T-pose arms, standing) self-contacts:", rest)
for name, kind, run, z, pkl, setup in CASES:
    for use_policy in (False, True):
        e, e2 = build(kind, run, setup)
        vn = VecNormalize.load(pkl or f"{run}/vecnormalize.pkl", DummyVecEnv([lambda: e])); vn.training = vn.norm_reward = False
        model = PPO.load(z or f"{run}/final_model.zip", device="cpu") if use_policy else None
        vn.seed(1); obs = vn.reset()
        if kind == "walk":
            e.set_command(*setup); e._sample_command()
        m2, d2 = e2.model, e2.data
        pairs, steps_hit, depth, n = Counter(), 0, 0.0, 0
        arm_hit, arm_depth = 0, 0.0
        for t in range(500):
            act = model.predict(obs, deterministic=True)[0] if model else np.zeros((1, e.nu))
            obs, _, done, _ = vn.step(act)
            if done[0]:
                break
            d2.qpos[:] = e.data.qpos; mujoco.mj_forward(m2, d2); n += 1
            hit = ahit = False
            for c in d2.contact[:d2.ncon]:
                fl = [g for g in (c.geom1, c.geom2) if m2.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
                if fl:
                    continue
                hit = True; depth = max(depth, -c.dist)
                pairs[tuple(sorted((body_name(m2, c.geom1), body_name(m2, c.geom2))))] += 1
                if any(k in body_name(m2, g) for g in (c.geom1, c.geom2) for k in ("shoulder", "elbow", "eblow")):
                    ahit = True; arm_depth = max(arm_depth, -c.dist)
            steps_hit += hit; arm_hit += ahit
        tag = "policy" if use_policy else "ref   "
        top = ", ".join(f"{a}<->{b} ({k})" for (a, b), k in pairs.most_common(3))
        print(f"{name:13s} {tag}: self-contact on {100 * steps_hit / max(n, 1):3.0f}% of steps, max {1000 * depth:.1f} mm | ARMS: {100 * arm_hit / max(n, 1):3.0f}% of steps, max {1000 * arm_depth:.1f} mm | {top}", flush=True)
