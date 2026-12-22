# johnny-rl: simulation and skill training

Johnny's skills are learned here, in a **MuJoCo** simulation of the robot (`johnny-design/mjcf/johnny_e1.xml`) with
**PPO** (Stable-Baselines3). The finished skills are then **exported** as plain files that the C++ runtime
(`johnny-core`) runs on the robot and checks itself against.

![skills](../johnny-design/images/johnny_skills.png)

## How a skill works
- A small neural network (66 inputs → 256 → 256 → 128 → 18 joint targets) runs at **50 Hz**.
- Inputs: gravity direction and gyro from the IMU, the command (speed, turn), joint positions and speeds, the
  previous action, a gait clock and the heading error.
- Walking uses a **reference gait** (a hand-designed, clock-driven stepping pattern) plus a learned correction on top.
  RL alone only ever learned to shuffle or stand still.
- Get-up, sit and scoot start from **keyframe scripts** found by search in simulation; get-up adds a learned correction.
- The servo model (stiffness, damping, torque–speed limit) is applied in the env; its values are estimates until
  `fit_sysid.py` fits them to measurements from the real servos.

## The current policies (robot model e1)

| Policy | Skill | Sim result |
|---|---|---|
| `omni_e1t` | walk forward/backward/sideways, turn, curves, stand, push recovery | 0–0.2 m/s, turn ±0.6 rad/s |
| `run_e1b` | fast walk | 0.32 m/s, 20 cm strides |
| `squat_e1c` | squat to any depth and stand up | 0 arm-body contacts |
| `oneleg_e1` | stand on either leg | 6 s, free foot 3.9 cm up |
| `getup3_e1` | get up from face-down, face-up or side | with up to 2 retries |
| keyframes | sit, scoot back/forward, stand from sitting | used for docking |

The full registry with deploy files and numbers: [rl/SIM2REAL_POLICIES.md](rl/SIM2REAL_POLICIES.md).

## Layout

| Path | What |
|---|---|
| `rl/*_env.py` | Gymnasium environments: `humanoid_env` (base: servo model, collisions), `walk_env`, `squat_env`, `oneleg_env`, `getup2_env` |
| `rl/train_*.py` | trainers (every run writes `runs/<name>/config.json`, checkpoints, TensorBoard logs) |
| `rl/runs/` | the kept trained policies (`final_model.zip` + `vecnormalize.pkl` + `config.json`) |
| `rl/*_report.py`, `rl/evals/` | evaluation: gait, energy, squat, one-leg, get-up, collisions, pushes |
| `rl/export_*.py`, `rl/verify_*.py` | **exports for johnny-core** and numpy reference checks |
| `rl/exports/` | the exported files: policies (`policy.json`, `weights.bin`, `golden.jsonl`), `kinematics/`, `collision/`, `keyframes/`, `posture/` and `loads/` datasets, `planner/` (LLM tools + bridge) |
| `rl/fit_sysid.py` | fits the sim servo model to real servo logs from `johnny-core`'s `johnny-sysid` |
| `stance/` | keyframe search (CEM): get-up, roll-over, sit, kneel-to-stand, scoot; `stance/keyframes/*.json` |
| `mjcf_scripts/` | builds `johnny_e1.xml` from the CAD export, lighter-print variants, COM checks |
| `rl/*REPORT*.md` | night reports: what was tried, what worked, numbers |

## Setup
```bash
cd johnny-rl
python3.12 -m venv .mjvenv
.mjvenv/bin/pip install mujoco gymnasium numpy "stable-baselines3[extra]" tensorboard imageio imageio-ffmpeg pillow
cd rl
../.mjvenv/bin/python verify_export.py              # exported policies match the trained ones
../.mjvenv/bin/python motion_report.py --help       # evaluate a policy
```
The live viewer needs `mjpython` (macOS). Training runs on CPU (the networks are small).

Scripts read the robot model from `JOHNNY_XML` or a `--xml` flag. Older scripts default to
`~/urdf/with-electronics/johnny_with_electronics/johnny_e1.xml`; in this repo that file is
`../johnny-design/mjcf/johnny_e1.xml`.

Not in git: the Python venvs, and `rl/exports/collision/bundle/` (109 MB of meshes for johnny-core);
rebuild the bundle with `rl/export_collision_model.py`.

More background for working on this code: [rl/CLAUDE.md](rl/CLAUDE.md).
