# johnny-core: plan (milestones, in order)

Each milestone lists what it needs and its **acceptance tests**. A milestone is done only when all of its tests
pass. The design is in [ARCHITECTURE.md](ARCHITECTURE.md), and status is tracked in [PROGRESS.md](PROGRESS.md).

---

## M1: Core runtime on the mock **(done, 2026-12-22)**
Built:
- CMake skeleton and the STS3215 bus driver (sync read with chunking and fallback)
- the joint layer
- ICM-45686 and INA226 drivers, Mahony
- the OO classes, AlertBus, BatteryManager, StateEstimator, TelemetryManager
- the 50 Hz loop with the configurable stage tree, and Safety
- the policy runtime
- MuJoCo self-collision

Acceptance (all met):
- [x] `johnny-tests` 73/73 pass on macOS
- [x] Policy golden replay: omni_e1t, run_e1b, squat_e1, oneleg_e1, every stage < 1e-5 (closed loop included)
- [x] Collision golden: 4076 poses with 0 link-pair mismatches; depth within 0.5 mm
- [x] `johnny-core --mock --hold` runs 50 Hz with 0 overruns and prints the stage table
- [x] Disabling the `safety/` group keeps the essential leaves running (test)

## M2: Hardware bring-up on the Pi, monitor only **(blocked: Pi unreachable)**
Needs:
- Pi access (praneethpi4.local)
- Praneeth's OK to stop `johnny-agent` during tests
- the real `robot_config.json` read from the Pi (ask before copying)
- the MuJoCo ≥ 3.15 aarch64 release and the collision bundle copied over

Steps:
1. Native build on the Pi (or cross-build), then `johnny-tests` on the Pi.
2. `johnny-bus-bench --port /dev/ttyACM0 --ids 1-18 --exclude 12 --cycles 1000 --slow`: register dump
   (return delay 7, P/D/I 21–23, acc 41, goal speed 46).
3. `johnny-core --config ~/johnny-agent/robot_config.json` in monitor mode (no torque) for 10 min.
4. IMU mount check: standing gravity_b vs `frames.gravity_obs_nominal`.
5. Kernel and jitter: stock vs PREEMPT_RT, isolcpus=3, governor performance.

Acceptance:
- [ ] `johnny-tests` pass on the Pi (aarch64). Pre-check on the Mac: `-DJOHNNY_MUJOCO=OFF` builds warning-free, 104/104
- [ ] fast sync read of 17 servos: p99 < 4 ms, missing replies < 0.1 %
- [ ] tick p99 < 8 ms (40 % of the budget) with collision on (`every_n_ticks` 1, or 2 if the check is > 1 ms)
- [ ] period jitter p99 < 1 ms, 0 overruns over 10 min
- [ ] obs→write p99 < 5 ms
- [ ] policy step (omni_e1t) < 0.5 ms on the Pi
- [ ] IMU tilt standing < 3° from nominal; Mahony yaw drift < 2°/min at rest
- [ ] every joint reads `calibrated()` true from the real config (square pose = 2048)

## M3: Skills and SkillManager, first motion **(software done on the mock; hardware steps blocked by M2)**
Needs: M2. A safety harness or gantry for the first powered tests.
Build:
- Skill base, SkillManager (resources, preconditions/canRun, transition graph, alert reactions)
- PolicySkill: WalkSkill first, then Squat (squat_e1c when ready), OneLeg, Run
- KeyframeSkill; Hold, Relax, SafeSit, EStop
- min-jerk start-pose blend; per-skill fall flag; ctrl-range clamp
- Velocity command; the posture classifier tuned on `posture.csv`; FK + foot contact from `kinematics.json`

Acceptance:
- [x] unit: transition-graph tests (Sitting + walk → stand_up chain …), Rejected reasons, disjoint-resource parallelism
- [x] golden replay of squat_e1c
- [x] unit: posture classifier accuracy ≥ 95 % per class on `posture.csv` (min 98.0 %, overall 99.67 %)
- [x] unit: FK golden (200 poses) < 1e-6 m (5e-15); geometric foot contact ≥ 98 % vs sim truth
- [x] mock closed loop: Walk enter → blend 1.5 s → policy, tilt < 5° at the switch, ctrl-range clamp active
- [x] FellDown alert → Relax on the next tick (mock); CriticalBattery and a leg ServoFault → SafeSit
- [x] GetUp skill (getup3_e1 golden PASS, 40 rad/s per-skill limit, retry on the mock) and the Sit keyframe
- [x] Walk ⇄ Run speed-matched hand-over; safe_sit stops the policy first
- [x] StandFromSit (= getup from Sitting, johnny-rl 10/10 nominal) and Scoot keyframes (scoot_back / scoot_fwd)
- [ ] on the robot: getup from face down and face up on a mat (spotter), 5/5
- [ ] on the robot (on the gantry): stand 60 s, walk forward 0.1 m/s for 10 s, stop; no falls, no overruns
- [~] sysid tool: step and chirp logs at 200+ Hz delivered to johnny-rl (`johnny-sysid` built, mock 200 Hz; robot run pending)

## M4: Studio protocol v2 + GoalManager / planner WS **(Studio server built on the mock, 2026-12-22; robot pending)**
Approved by Praneeth on 2026-12-22: johnny-core replaces `johnny_agent.py` for the bus. Built:
- the Studio WS server on :8765 (`--studio`), with the agent's wire format and telemetry
- OperatorSource, the bus service window and the authority rules
- the v2 commands
- GoalManager and the planner WS :8766

Phase 2: the dock UART transport. Design: ARCHITECTURE.md §13.

Acceptance:
- [x] the protocol-level agent test against `johnny-core --mock --studio`:
      `tools/studio_protocol_test.py` (36 checks, all pass).
  - It covers what `johnny-agent/tests/test_agent.py` checks in-process: square-pose zero, direction flip, and
    the speed/acc reset.
  - It also covers the smoke_ui flows: set position, registers, zero, config, wiggle, rest pose, gesture + stop
    and scan, plus the v2 commands and the authority rules.
  - `test_agent.py` itself imports johnny_agent.py and can't run against another process.
- [x] 0 overruns on the mock with Studio connected and polling (20 Hz telemetry, bus tools, gestures)
- [x] unit: wire prefix, operator motion rate-limited, lease pause / refuse while a skill runs, torque off wins,
      server commands in-process (tests/test_studio.cpp)
- [ ] `johnny-studio/tests/smoke_ui.py` against `johnny-core --mock --studio 8766`. Not run yet: it drives a
      Studio server instance and writes Studio's settings file, and the owner's Studio.app was running.
- [ ] Studio UI on the robot: connect, telemetry, set_joints, play_gesture, the bus tools, while walking (refusals)
- [ ] dock UART (/dev/serial0, 921600) on the same handle()
- [x] Goal tests: lifecycle events for every status; trained-range clamps reported; timeout and heartbeat → stand;
      an operator goal preempts a planner goal (tests/test_goals.cpp, test_ws.cpp)
- [~] A scripted planner client (Python) runs "stand, walk, turn 90°, sit": on the mock ✓ (johnny-rl
      planner_bridge.py --demo, 2026-12-22); on the robot pending

## M5: ROS 2 package (`johnny_ros2`, Jazzy)
Needs: M4, and Praneeth's choice of ROS 2 distro and OS on the Pi.
Build: JointState / Imu / BatteryState / Alert publishers; /cmd_vel; skill services; the `/johnny/execute_goal`
action; `johnny_msgs`.

Acceptance:
- [ ] `colcon build` with `JOHNNY_ROS2=ON`; the core still builds and tests with it OFF
- [ ] `ros2 topic hz /joint_states` ≈ 50 Hz; `ros2 action send_goal /johnny/execute_goal` gives feedback + result
- [ ] the node never runs the loop: killing the ros2 node does not affect the RT tick (test)

## M6+: see [FUTURE.md](FUTURE.md)
