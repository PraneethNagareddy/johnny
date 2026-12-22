"""Verify SIM2REAL_POLICIES.md: every path it lists exists, and every policy loads and runs (run from rl/).

    python check_registry.py [--xml other.xml]   (--xml: run every policy on a different model, e.g. descriptor3 with electronics)

1. File check: every `runs/...` path in backticks must exist.
2. Smoke test per policy: load zip + VecNormalize pkl + config.json into the right env, check the observation/action
   sizes match the network, run a short deterministic episode (no pushes, no obs noise) and report fall / NaN, plus a
   one-line skill metric (speed for walkers, knee for squat, standing for get-up).
"""
import re, sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, ".")
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

XML = sys.argv[sys.argv.index("--xml") + 1] if "--xml" in sys.argv else None
DOC = Path("SIM2REAL_POLICIES.md").read_text()

# ---- 1. paths ----
paths = sorted(set(re.findall(r"`(runs/[^`\s]+)`", DOC)))
missing = [p for p in paths if "..." not in p and not Path(p).exists()]
print(f"paths listed: {len(paths)}  missing: {len(missing)}")
for p in missing:
    print("  MISSING", p)

# ---- 2. smoke tests: (name, env kind, zip, pkl, run dir, command) ----
W = "walk"
POL = [
    ("walk_v7b@14M", W, "runs/walk_v7b/ckpt/ppo_13999944_steps.zip", "runs/walk_v7b/ckpt/ppo_vecnormalize_13999944_steps.pkl", "runs/walk_v7b", (0.15, 0, 0)),
    ("omni_v4 fwd", W, "runs/omni_v4/final_model.zip", "runs/omni_v4/vecnormalize.pkl", "runs/omni_v4", (0.15, 0, 0)),
    ("omni_v4 back", W, "runs/omni_v4/final_model.zip", "runs/omni_v4/vecnormalize.pkl", "runs/omni_v4", (-0.15, 0, 0)),
    ("omni_v4 spin", W, "runs/omni_v4/final_model.zip", "runs/omni_v4/vecnormalize.pkl", "runs/omni_v4", (0, 0, 0.6)),
    ("omni_v4 arc", W, "runs/omni_v4/final_model.zip", "runs/omni_v4/vecnormalize.pkl", "runs/omni_v4", (0.15, 0, 0.4)),
    ("run_v2", W, "runs/run_v2/final_model.zip", "runs/run_v2/vecnormalize.pkl", "runs/run_v2", (0.35, 0, 0)),
    ("squat_v1", "squat", "runs/squat_v1/final_model.zip", "runs/squat_v1/vecnormalize.pkl", "runs/squat_v1", 1.0),
    ("oneleg_v4 left", "oneleg", "runs/oneleg_v4/final_model.zip", "runs/oneleg_v4/vecnormalize.pkl", "runs/oneleg_v4", 1),
    ("oneleg_v4 right", "oneleg", "runs/oneleg_v4/final_model.zip", "runs/oneleg_v4/vecnormalize.pkl", "runs/oneleg_v4", -1),
    ("getup2_v1 face-up", "getup2", "runs/getup2_v1/final_model.zip", "runs/getup2_v1/vecnormalize.pkl", "runs/getup2_v1", 0),
    ("getup2_v1 face-down", "getup2", "runs/getup2_v1/final_model.zip", "runs/getup2_v1/vecnormalize.pkl", "runs/getup2_v1", 1),
]

# --e1: test the policies retrained on johnny_e1.xml (final models of runs/<skill>_e1) instead of the registry ones
if "--e1" in sys.argv:
    E1 = {"walk_v7b@14M": "omni_e1t", "omni_v4 fwd": "omni_e1t", "omni_v4 back": "omni_e1t", "omni_v4 spin": "omni_e1t",
          "omni_v4 arc": "omni_e1t", "run_v2": "run_e1b", "squat_v1": "squat_e1", "oneleg_v4 left": "oneleg_e1",
          "oneleg_v4 right": "oneleg_e1", "getup2_v1 face-up": "getup3_e1", "getup2_v1 face-down": "getup3_e1"}
    POL = [((E1[n] + " " + n.split(" ", 1)[1]) if " " in n else E1[n],
            k, f"runs/{E1[n]}/final_model.zip", f"runs/{E1[n]}/vecnormalize.pkl", f"runs/{E1[n]}", c)
           for n, k, z, pk, r, c in POL if E1.get(n) and Path(f"runs/{E1[n]}/final_model.zip").exists()]


def make(kind, run, cmd):
    kw = json.load(open(f"{run}/config.json")); kw = kw.get("env_kwargs", kw)
    if XML:
        kw["xml_path"] = XML
    if kind == W:
        from walk_env import WalkEnv
        kw.update(max_push_bw=0.0, obs_noise=False, cmd_mix=None)
        e = WalkEnv(**kw); e.set_command(*cmd); return e, 10.0
    if kind == "squat":
        from squat_env import SquatEnv
        kw.update(obs_noise=False); e = SquatEnv(**kw); e.set_depth(cmd); return e, 5.0
    if kind == "oneleg":
        from oneleg_env import OneLegEnv
        kw.update(obs_noise=False); e = OneLegEnv(**kw); e.set_side(cmd); return e, 6.0
    from getup2_env import GetUp2Env
    kw.update(retries=2, supine_p=1.0 if cmd == 0 else 0.0); e = GetUp2Env(**kw); return e, None


ok_all = True
for name, kind, z, pkl, run, cmd in POL:
    try:
        env, secs = make(kind, run, cmd)
        vn = VecNormalize.load(pkl, DummyVecEnv([lambda: env])); vn.training = vn.norm_reward = False
        model = PPO.load(z, device="cpu")
        assert model.observation_space.shape == env.observation_space.shape, (model.observation_space.shape, env.observation_space.shape)
        assert model.action_space.shape == (env.nu,)
        vn.seed(123); obs = vn.reset()
        if kind == W:
            env.set_command(*cmd); env._sample_command()
        n = int(secs / env.control_dt) if secs else 10 ** 6
        fell, vals, t = False, [], 0
        while t < n:
            obs, _, done, info = vn.step(model.predict(obs, deterministic=True)[0]); i = info[0]; t += 1
            if kind == W and t > 50:
                vals.append((i["vx"], i["yaw_rate"]))
            if kind == "squat":
                vals.append(i["knee"])
            if kind == "oneleg" and i["l"] > 0.99:
                vals.append(i["clear_r"] if cmd > 0 else i["clear_l"])
            if done[0]:
                if kind == "getup2":
                    fell = not i.get("standing", False)
                else:
                    fell = bool(i.get("fell", True))
                break
        if not np.isfinite(obs).all():
            raise RuntimeError("NaN in observation")
        if kind == W:
            v = np.mean(vals, axis=0); metric = f"cmd {cmd} -> vx {v[0]:+.3f} m/s, yaw {v[1]:+.2f} rad/s"
        elif kind == "squat":
            metric = f"knee max {np.degrees(max(vals)):.0f} deg (ref {np.degrees(env.knee_max * cmd):.0f})"
        elif kind == "oneleg":
            metric = f"side {cmd:+d}: free foot min clearance while lifted {100 * min(vals):.1f} cm" if vals else "never lifted"
            fell = fell or not vals or min(vals) < 0.004
        else:
            metric = f"start {env.start_mode}: standing at end {i['standing']} after {t * env.control_dt:.1f} s, tries {i['tries']}"
        status = "FAIL" if fell else "ok"
        ok_all &= not fell
        print(f"{status:4s} {name:22s} obs {env.observation_space.shape[0]:3d} | {metric}")
    except Exception as ex:                                  # report and keep going
        ok_all = False
        print(f"FAIL {name:22s} {type(ex).__name__}: {ex}")
print("ALL OK" if ok_all and not missing else "SOME CHECKS FAILED")
