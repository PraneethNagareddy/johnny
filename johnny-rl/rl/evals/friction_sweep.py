"""Friction sweep for the johnny_e1 policies (run from rl/):

    ../.mjvenv/bin/python evals/friction_sweep.py [--mu 0.8,0.5,0.4,0.3,0.25,0.2,0.15] [--seeds 3]

Same policies/commands/episode lengths as `check_registry.py --e1`, but the sliding friction of EVERY geom (floor,
feet, battery holder, hands) is pinned to mu after each reset. MuJoCo uses max(friction) of the two touching geoms,
so to model "PLA foot on polished tile" both sides must be lowered. Training randomises 0.8 x U(0.5, 1.25) = 0.4..1.0.

Per (policy, mu): falls out of N seeds, the skill metric (as in check_registry) and, for walkers, foot slip =
mean horizontal speed of a foot whose sole is within 2 mm of the floor on two consecutive steps, in mm/s. A planted foot should be ~0; a slip of tens of
mm/s means the stance foot skates.
"""
import sys, json, argparse, numpy as np
sys.path.insert(0, ".")
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

p = argparse.ArgumentParser()
p.add_argument("--mu", default="0.8,0.5,0.4,0.3,0.25,0.2,0.15")
p.add_argument("--seeds", type=int, default=3)
a = p.parse_args()
MUS = [float(x) for x in a.mu.split(",")]

W = "walk"
POL = [("omni_e1t fwd", W, "omni_e1t", (0.15, 0, 0)), ("omni_e1t back", W, "omni_e1t", (-0.15, 0, 0)),
       ("omni_e1t spin", W, "omni_e1t", (0, 0, 0.6)), ("omni_e1t arc", W, "omni_e1t", (0.15, 0, 0.4)),
       ("omni_e1t side", W, "omni_e1t", (0, 0.08, 0)), ("omni_e1t stand", W, "omni_e1t", (0, 0, 0)),
       ("run_e1b", W, "run_e1b", (0.35, 0, 0)), ("squat_e1", "squat", "squat_e1", 1.0),
       ("oneleg_e1 left", "oneleg", "oneleg_e1", 1), ("oneleg_e1 right", "oneleg", "oneleg_e1", -1),
       ("getup3_e1 face-up", "getup2", "getup3_e1", 0), ("getup3_e1 face-down", "getup2", "getup3_e1", 1)]


def make(kind, run, cmd):
    kw = json.load(open(f"runs/{run}/config.json")); kw = kw.get("env_kwargs", kw)
    if kind == W:
        from walk_env import WalkEnv
        kw.update(max_push_bw=0.0, obs_noise=False, cmd_mix=None); e = WalkEnv(**kw); e.set_command(*cmd); return e, 10.0
    if kind == "squat":
        from squat_env import SquatEnv
        kw.update(obs_noise=False); e = SquatEnv(**kw); e.set_depth(cmd); return e, 5.0
    if kind == "oneleg":
        from oneleg_env import OneLegEnv
        kw.update(obs_noise=False); e = OneLegEnv(**kw); e.set_side(cmd); return e, 6.0
    from getup2_env import GetUp2Env
    kw.update(retries=2, supine_p=1.0 if cmd == 0 else 0.0); e = GetUp2Env(**kw); return e, None


def pin_friction(env, mu):
    orig = env.reset
    def reset(*args, **kw):
        out = orig(*args, **kw)
        env.model.geom_friction[:, 0] = mu
        return out
    env.reset = reset


def episode(kind, run, cmd, mu, seed):
    env, secs = make(kind, run, cmd)
    pin_friction(env, mu)
    vn = VecNormalize.load(f"runs/{run}/vecnormalize.pkl", DummyVecEnv([lambda: env])); vn.training = vn.norm_reward = False
    model = PPO.load(f"runs/{run}/final_model.zip", device="cpu")
    vn.seed(seed); obs = vn.reset()
    assert abs(env.model.geom_friction[0, 0] - mu) < 1e-9
    if kind == W:
        env.set_command(*cmd); env._sample_command()
    m, d = env.model, env.data
    fg = list(env.foot_geoms)                       # foot mesh geoms; geom_xpos = mesh centre (body frames sit at the CAD origin)
    n = int(secs / env.control_dt) if secs else 10 ** 6
    vals, slip, prev, t, i = [], [], None, 0, {}
    while t < n:
        obs, _, done, info = vn.step(model.predict(obs, deterministic=True)[0]); i = info[0]; t += 1
        if done[0]:
            break
        fp = d.geom_xpos[fg].copy()
        down = [env._geom_bottom(g) < 0.002 for g in fg]   # sole within 2 mm of the floor = planted
        if kind == W and t > 50:
            vals.append((i["vx"], i["yaw_rate"]))
            if prev is not None:
                for k in range(len(fg)):
                    if down[k] and prev_down[k]:
                        slip.append(np.linalg.norm(fp[k, :2] - prev[k, :2]) / env.control_dt)
        prev_down = down
        if kind == "squat":
            vals.append(i["knee"])
        if kind == "oneleg" and i.get("l", 0) > 0.99:
            vals.append(i["clear_r"] if cmd > 0 else i["clear_l"])
        prev = fp
    if kind == "getup2":
        fell = not i.get("standing", False)
    else:
        fell = t < n and bool(i.get("fell", True))
    if kind == "oneleg":
        fell = fell or not vals or min(vals) < 0.004
    if kind == W:
        v = np.mean(vals, axis=0) if vals else (np.nan, np.nan)
        met = (v[0], v[1], 1000 * np.mean(slip) if slip else np.nan)
    elif kind == "squat":
        met = (np.degrees(max(vals)) if vals else np.nan,)
    elif kind == "oneleg":
        met = (100 * min(vals) if vals else np.nan,)
    else:
        met = (t * env.control_dt, i.get("tries", 0))
    return fell, met


print(f"mu values {MUS}, {a.seeds} seeds each. walkers: vx / yaw rate / planted-foot slip; squat: knee deg; "
      f"oneleg: min clearance cm; getup: seconds, tries")
for name, kind, run, cmd in POL:
    for mu in MUS:
        res = [episode(kind, run, cmd, mu, s) for s in range(a.seeds)]
        falls = sum(f for f, _ in res)
        mets = np.nanmean(np.array([m for _, m in res], float), axis=0)
        if kind == W:
            s = f"vx {mets[0]:+.3f} (cmd {cmd[0]:+.2f}/{cmd[1]:+.2f})  yaw {mets[1]:+.2f} (cmd {cmd[2]:+.1f})  slip {mets[2]:5.1f} mm/s"
        elif kind == "squat":
            s = f"knee max {mets[0]:.0f} deg"
        elif kind == "oneleg":
            s = f"min clearance {mets[0]:.1f} cm"
        else:
            s = f"{mets[0]:.1f} s, tries {mets[1]:.1f}"
        print(f"{name:20s} mu {mu:4.2f}  falls {falls}/{a.seeds}  {s}", flush=True)
