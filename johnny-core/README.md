# johnny-core

> **Part of the [johnny](../README.md) monorepo.** This module is the **C++ runtime that runs on Johnny's Raspberry Pi**:
> it talks to the 18 servos and the sensors, estimates the robot's state, runs the RL policies and keyframe skills
> exported by [johnny-rl](../johnny-rl/), enforces safety (self-collision, battery, servo temperature/overload, falls),
> and takes goals from a local LLM planner over a WebSocket. Paths below that start with `~/PycharmProjects/johnny-rl`
> are `../johnny-rl` in this repo.

On-robot C++20 runtime for Johnny, the 18-DOF humanoid (Raspberry Pi 4B, 18× STS3215, ICM-45686, INA226).

## START HERE
| file | what |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | the design: classes (mermaid diagram), threads, the stage tree, safety and collision, skills, the planner Goal schema, Studio v2, ROS 2 |
| [PLAN.md](PLAN.md) | milestones M1–M5 with acceptance tests |
| [PROGRESS.md](PROGRESS.md) | what is done, measured numbers, known issues, decisions and why, what's needed from Praneeth or the hardware |
| [FUTURE.md](FUTURE.md) | unscheduled features |
| `~/PycharmProjects/johnny-rl/rl/CORE_COLLAB_NIGHT_REPORT.md` | the sim/RL side: exports, sim facts, collision findings |

## Build and test
```bash
cmake -S . -B build && cmake --build build -j8     # fetches nlohmann_json + GoogleTest
./build/johnny-tests                               # 113 tests; policy and collision goldens read
                                                   # ../johnny-rl/rl/exports (skipped if missing)
```
Options:
- `-DJOHNNY_MUJOCO=OFF` builds without self-collision.
- `-DMUJOCO_ROOT=<mujoco release>` points to MuJoCo (the default is the wheel in `../johnny-rl/.mjvenv`).
- `-DJOHNNY_RL_EXPORTS=<dir>` points to the policy and collision exports.
- Cross-build: `-DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake`.

## Run
```bash
# mock robot on the Mac
./build/johnny-core --mock --hold --seconds 5 --rt-config config/rt_loop.json \
    --collision-model ../johnny-rl/rl/exports/collision/johnny_collision.xml
./build/johnny-bus-bench --mock --ids 1-18 --exclude 12 --slow
./build/johnny-sysid --mock --config tests/data/robot_config.json --joints right-arm-elbow,right-arm-pitch --out sysid
#   real bus: --port /dev/ttyACM0 --config ~/johnny-agent/robot_config.json ... --confirm  (robot on a stand)
./build/johnny-core --mock --skills config/skills.json --planner 8766   # + johnny-rl planner_bridge.py --demo --host 127.0.0.1
# on the Pi (stop johnny-agent first; monitor only, no torque)
./build/johnny-bus-bench --port /dev/ttyACM0 --ids 1-18 --exclude 12 --cycles 1000 --slow
./build/johnny-core --config ~/johnny-agent/robot_config.json --rt-config config/rt_loop.json
# Studio talks to johnny-core instead of johnny-agent (same port and protocol; stop johnny-agent first)
./build/johnny-core --config ~/johnny-agent/robot_config.json --rt-config config/rt_loop.json \
    --skills config/skills.json --no-chain --studio 8765
../johnny-studio/.venv/bin/python tools/studio_protocol_test.py   # Mac: protocol acceptance vs --mock --studio
tools/pi_acceptance.sh --minutes 10      # all PLAN.md M2 measurements in one go (monitor only, logs to acceptance-*/)
```

## Sysid how-to (actuator fit for johnny-rl)
1. Pi, johnny-agent stopped, Johnny on a stand (or hung up) with the limbs free; the real config on the Pi.
2. Pose for the **static hold** (load → torque calibration): the tested joint must carry a real gravity load. At the
   T-pose the right-arm-pitch only sees ~0.064 N·m (~2 % load: too small). Put the arm-pitch ~0.7 rad from hanging
   (~45° forward of down: ~0.15 N·m), or use a leg joint with the robot on a stand, or a known weight on the hand.
   `--static-offset RAD` moves the joint there from the start pose for the 3 s hold.
3. Run at least 2 joints with different inertia / gravity (one light joint is not identifiable):
   `./build/johnny-sysid --port /dev/ttyACM0 --config ~/johnny-agent/robot_config.json --joints right-arm-elbow,right-arm-pitch --out sysid --confirm`
   (27 s per joint: settle, static hold, steps ±0.1/±0.3/±0.6, chirp 0.2→8 Hz; aborts on fault / 60 °C / stall).
4. Copy `sysid_*.csv` + `.csv.json` to the Mac and fit in johnny-rl:
   `../.mjvenv/bin/python rl/fit_sysid.py --csv sysid_right-arm-elbow.csv sysid_right-arm-pitch.csv --out fit.json`
- Convention: `goal_rad` / `pos_rad` are relative to `start_ticks` in servo direction:
  q_mjcf = `start_pose_mjcf_rad[joint]` + `sign` · rad.

