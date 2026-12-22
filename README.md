# Johnny

Johnny is a small, home-built **18-DOF humanoid robot**: about 35 cm tall and about 2 kg, with 18 Feetech STS3215 servos
and a Raspberry Pi 4B. Its skills are learned in simulation (MuJoCo + reinforcement learning) and run on the robot by
a C++ runtime. A desktop app (Johnny Studio) and a small agent on the Pi show live telemetry and let you set up the servos, pose the robot and record gestures.

![Johnny from the front, three-quarter, side and back](johnny-design/images/johnny_overview.png)

<p align="center"><img src="johnny-design/images/johnny_three_quarter.png" width="420" alt="Johnny, three-quarter view"></p>

## Hardware

| | |
|---|---|
| Size and mass | ~35 cm tall, 2.06 kg in the simulation model (all electronics included) |
| Joints | 18 Feetech **STS3215** 12 V serial-bus servos: 6 per leg (hip ×3, knee, ankle ×2), 3 per arm (shoulder ×2, elbow) |
| Computer | Raspberry Pi 4B, one FE-URT serial adapter driving all 18 servos on one bus |
| Sensors | ICM-45686 IMU, INA226 battery voltage/current monitor, servo position/load/temperature feedback |
| Power | 3S1P lithium pack (3× 21700 cells), Daly smart BMS, XT60 power distribution |
| Feet | printed soles (1.5 mm silicone soles planned) |

## What Johnny can do (in simulation, real-robot tests pending)

![Johnny's skills in simulation](johnny-design/images/johnny_skills.png)

| Skill | How | Result in sim |
|---|---|---|
| Walk: forward, backward, sideways, turn, curves | one RL policy (`omni_e1t`) on a clock-driven reference gait | 0–0.2 m/s forward, turn ±0.6 rad/s, survives pushes |
| Fast walk | RL policy (`run_e1b`) | 0.32 m/s, 20 cm strides |
| Squat | RL policy (`squat_e1c`) | any depth, arms never touch the body |
| Stand on one leg | RL policy (`oneleg_e1`) | either leg for 6 s |
| Get up after a fall | keyframe script + RL residual (`getup3_e1`), with retries | face-down, face-up and side starts |
| Sit down, scoot, stand up from sitting | keyframe scripts (+ the get-up policy) | used for docking |

## Repository layout

```
johnny/
├── johnny-design/   the robot model: MuJoCo MJCF files, 71 CAD meshes, joint map, design renders
├── johnny-rl/       simulation and training: envs, PPO trainers, trained policies, exports for the runtime
├── johnny-core/     the C++20 runtime on the Pi: servo bus, sensors, state estimation, policy runner, safety, LLM planner port
├── johnny-studio/   desktop app (Mac): live telemetry on the 3D model, servo tools, poses and gestures
└── johnny-agent/    Python server on the Pi that Johnny Studio talks to (telemetry, servo setup, gesture playback)
```

| Module | Language / build | What it does | Read |
|---|---|---|---|
| [johnny-design](johnny-design/) | MJCF (XML) + STL, no build | The single source of the robot's geometry, masses and joints. Everything else loads these files. | [README](johnny-design/README.md) |
| [johnny-rl](johnny-rl/) | Python 3.12, MuJoCo, Stable-Baselines3 | Trains the skills in simulation and **exports** them (weights, reference outputs, kinematics, collision model, datasets) for the robot. | [README](johnny-rl/README.md) |
| [johnny-core](johnny-core/) | C++20, CMake (cross-compiles for the Pi) | Runs on the robot: 50 Hz control loop, policies, skills, alerts, safety guards, self-collision check, odometry, planner WebSocket. | [README](johnny-core/README.md) |
| [johnny-studio](johnny-studio/) | Python + HTML/JS, own venv | The operator's app on the Mac: 3D view with live telemetry, per-servo control and setup, gesture recording and replay. | [README](johnny-studio/README.md) |
| [johnny-agent](johnny-agent/) | Python (on the Pi) | Studio's robot-side server: streams telemetry, runs Studio's servo and gesture commands; `--mock` simulates the robot on the Mac. | [README](johnny-agent/README.md) |

Each module keeps its own language, dependencies and build; they share **files**, not code.
On the Pi, johnny-agent (manual setup and gestures) and johnny-core (autonomous skills) both drive the servo bus, so
one runs at a time; see [johnny-agent/README.md](johnny-agent/README.md#johnny-agent-vs-johnny-core-and-its-planner-port).

```
johnny-design  ──MJCF + meshes──►  johnny-rl  ──exports (policy.json, weights, goldens, keyframes)──►  johnny-core (on the Pi)
      │                                                                                                   ▲      ▲
      └──────────────MJCF──────────────►  johnny-studio ── WS :8765 ──► johnny-agent (on the Pi)              │
                                                                       local LLM planner (Mac) ── WS :8766 ──┘
```

## Getting started

```bash
# simulation and training (johnny-rl)
cd johnny-rl && python3.12 -m venv .mjvenv && .mjvenv/bin/pip install -r requirements.txt
cd rl && ../.mjvenv/bin/python verify_export.py exports/omni_e1t      # check an exported policy

# on-robot runtime (johnny-core), on the Mac with a simulated robot (uses johnny-rl's .mjvenv for MuJoCo)
cd johnny-core && cmake -S . -B build && cmake --build build -j8 && ./build/johnny-tests

# desktop app (johnny-studio) with a simulated robot: press "Mock robot"
cd johnny-studio && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python johnny_studio.py

# Pi agent: deploy from the Mac (see johnny-agent/README.md)
cd johnny-agent && ./deploy_pi.sh pi@johnny.local

# redraw the design images
cd johnny-design && python tools/render_views.py
```

## Status (22 Dec 2026)
- All skills work in simulation; the C++ runtime reproduces every policy's Python output exactly and passes 106 tests on a mock robot.
- Next: identify the real servo dynamics on the robot (`johnny-core` `johnny-sysid` → `johnny-rl/rl/fit_sysid.py`), then run the skills on the real robot.
- Plans and progress: [johnny-core/PLAN.md](johnny-core/PLAN.md), [johnny-core/PROGRESS.md](johnny-core/PROGRESS.md),
  [johnny-rl/rl/CORE_COLLAB_NIGHT_REPORT.md](johnny-rl/rl/CORE_COLLAB_NIGHT_REPORT.md), [johnny-studio/progress.md](johnny-studio/progress.md).

## History
This repository merges three earlier repositories (johnny-core, johnny-rl, johnny-studio), with their full commit
history; the robot model was added as `johnny-design` and the Pi agent split out of johnny-studio as `johnny-agent`.
The code finds everything by relative paths. Older docs and reports still mention the previous locations
(`~/CLionProjects/johnny-core`, `~/PycharmProjects/johnny-rl`, `~/PycharmProjects/johnny-studio`,
`~/urdf/with-electronics/...`); inside this repo they are the folders above.
