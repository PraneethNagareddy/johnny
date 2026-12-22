"""Retrain every skill on johnny_e1.xml (electronics model) by fine-tuning the best descriptor2 policy of each skill.

Replays each parent's saved train_args.json with: --xml johnny_e1, a new run name, init from the parent's weights +
VecNormalize stats, lr 1.5e-4, log_std -2.0 (low exploration noise; see CLAUDE.md), and a smaller env count so all
jobs fit on the 18-core machine at once. Rewards are exactly the parents' (documented in WALK_NIGHT_REPORT.md /
SIM2REAL_POLICIES.md) - only the robot changed.

    python launch_e1.py            # launch all;  python launch_e1.py --dry  to print the commands
"""
import json, subprocess, sys
XML = "/Users/nagareddy/urdf/with-electronics/johnny_with_electronics/johnny_e1.xml"
PY = "../.mjvenv/bin/python"
# name, trainer, parent run, parent zip, parent pkl, envs, steps
JOBS = [
    ("walk_e1",   "train_walk.py",   "walk_v7b",  "runs/walk_v7b/ckpt/ppo_13999944_steps.zip", "runs/walk_v7b/ckpt/ppo_vecnormalize_13999944_steps.pkl", 4, 16_000_000),
    ("omni_e1",   "train_walk.py",   "omni_v4",   "runs/omni_v4/final_model.zip",  "runs/omni_v4/vecnormalize.pkl",  4, 16_000_000),
    ("run_e1",    "train_walk.py",   "run_v2",    "runs/run_v2/final_model.zip",   "runs/run_v2/vecnormalize.pkl",   3, 14_000_000),
    ("squat_e1",  "train_squat.py",  "squat_v1",  "runs/squat_v1/final_model.zip", "runs/squat_v1/vecnormalize.pkl", 2, 6_000_000),
    ("oneleg_e1", "train_oneleg.py", "oneleg_v4", "runs/oneleg_v4/final_model.zip","runs/oneleg_v4/vecnormalize.pkl",2, 6_000_000),
    # round 2: omni_e1 fell on back->stop transitions (arc>spin>back>stop 4/10 falls, omni_v4 on descriptor2: 0/10);
    # more "stand" and "back" commands so those transitions get practised, full command range from the start
    ("omni_e1b",  "train_walk.py",   "omni_e1",   "runs/omni_e1/final_model.zip",  "runs/omni_e1/vecnormalize.pkl", 12, 8_000_000,
     {"cmd_mix": '{"fwd":0.2,"back":0.25,"spin":0.15,"arc":0.2,"stand":0.2}', "cmd_start": 1.0}),
    # round 3: standing with the feet 29 cm apart (walk_e1) / 21 cm (omni_e1b) vs 12 cm rest width -> stance-width reward
    ("walk_e1b",  "train_walk.py",   "walk_e1",   "runs/walk_e1/final_model.zip",  "runs/walk_e1/vecnormalize.pkl",  8, 6_000_000,
     {"stance_w": 2.0, "cmd_start": 1.0}),
    ("omni_e1c",  "train_walk.py",   "omni_e1b",  "runs/omni_e1b/final_model.zip", "runs/omni_e1b/vecnormalize.pkl", 8, 6_000_000,
     {"stance_w": 2.0, "cmd_start": 1.0}),
    # round 4: push recovery - omni_e1c never saw pushes (0.2 BW standing 9/10); push curriculum up to 0.3 BW
    ("omni_e1d",  "train_walk.py",   "omni_e1c",  "runs/omni_e1c/final_model.zip", "runs/omni_e1c/vecnormalize.pkl", 12, 10_000_000,
     {"max_push_bw": 0.3}),
    # round 4b: sidestepping (new skill) - "side" command mode + a sideways leg-sweep reference on the abduction joint
    # (ref_side) + a feet-too-close penalty (no self-collision while walking). Stats: lateral-cmd obs variance widened.
    ("omni_e1s",  "train_walk.py",   "omni_e1c",  "runs/omni_e1c/final_model.zip", "runs/omni_e1c/vecnormalize_vyfix.pkl", 8, 12_000_000,
     {"cmd_mix": '{"fwd":0.15,"back":0.15,"spin":0.15,"arc":0.15,"side":0.25,"stand":0.15}', "max_vy": 0.08,
      "ref_side": 1.0, "min_width_w": 1.0}),
    # round 5: one policy for everything incl. pushes. omni_e1d (0.3 BW, magnitude U(0.1,1)) only fixed small walking pushes;
    # shoves from the front (falling backwards, COM 11 mm behind the feet) still fail >= 0.2 BW -> stronger pushes U(0.4,1).
    ("omni_e1t",  "train_walk.py",   "omni_e1s",  "runs/omni_e1s/final_model.zip", "runs/omni_e1s/vecnormalize.pkl", 12, 12_000_000,
     {"max_push_bw": 0.3, "push_min_frac": 0.4}),
    # round 6: run_e1 feet overlap on 13% of steps (13 mm, convex hulls; walking trains without self-collision)
    # -> the feet-too-close penalty that made omni_e1s/e1t contact-free
    ("run_e1b",   "train_walk.py",   "run_e1",    "runs/run_e1/final_model.zip",   "runs/run_e1/vecnormalize.pkl",   10, 8_000_000,
     {"min_width_w": 1.0, "cmd_start": 1.0}),
]
SKIP = {"run_name", "init_model", "init_stats", "xml", "envs", "steps", "lr", "log_std_init"}


def cmd(name, trainer, parent, zp, pk, envs, steps, overrides=None):
    a = json.load(open(f"runs/{parent}/train_args.json")); a.update(overrides or {})
    c = [PY, trainer, "--xml", XML, "--run-name", name, "--envs", str(envs), "--steps", str(steps),
         "--init-model", zp, "--init-stats", pk, "--lr", "1.5e-4", "--log-std-init", "-2.0"]
    for k, v in a.items():
        if k in SKIP or v is None or v is False:
            continue
        flag = "--" + k.replace("_", "-")
        c += [flag] if v is True else [flag, str(v)]
    return c


if __name__ == "__main__":
    only = [x for x in sys.argv[1:] if not x.startswith("--")]
    for j in JOBS:
        if only and j[0] not in only:
            continue
        c = cmd(*j)
        print(" ".join(c), "\n")
        if "--dry" not in sys.argv:
            subprocess.Popen(c, stdout=open(f"runs_{j[0]}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
