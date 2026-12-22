# johnny-rl ↔ johnny-core collaboration: night of 21–22 Dec 2026

**START HERE (future sessions).** This file records what the johnny-rl session did for the C++ on-robot core, and what was decided.
Praneeth's instructions for the night: the two Claude sessions work together; the cutoff is 07:00 IST.

- **johnny-core** (CLion session "johnny-core-62"): `/Users/nagareddy/CLionProjects/johnny-core`.
  Its own docs: `ARCHITECTURE.md` (v0.4+), `PLAN.md`, `PROGRESS.md`, `FUTURE.md`, `README.md`.
- **johnny-rl** (this repo): it owns the policies, the sim, and every export the core consumes.
- **johnny-studio** (`~/PycharmProjects/johnny-studio`): the Mac app + Pi agent.
  Its session ("Johnny-agent installation on Raspberry Pi", Remote Control) was offline; a briefing message is queued for it.

---

## 1. Architecture: what Praneeth asked for and what was agreed

The full design lives in johnny-core's `ARCHITECTURE.md`. Summary:

| Area | Decision |
|---|---|
| Language / process | C++20, one process on the Pi 4B. A 50 Hz SCHED_FIFO RT thread; separate threads for the IMU (400 Hz Mahony), the alert dispatcher, net, telemetry and ROS 2. |
| Classes (Praneeth's names) | `Servo`, `Joint` (calibration, radians in MJCF coords), `Hand`, `Hip` (accessors by physical axis: `abduction()/yaw()/pitch()`), `Leg`, `Imu`/`Gyro`, `VoltageSensor` (INA226), `BatteryManager` (`isDischarging/isCharging/batteryLevelEstimate/isLowBattery/isCriticallyLowBattery`, 3S1P), `TelemetryManager`, `Robot` (composes all; joints in MJCF order) |
| Alerts | `AlertBus`: lock-free queue from the RT thread, plus a dispatcher thread that calls the subscribers. Types include LowBattery, CriticalBattery, Charging, FellDown, StoodUp, Walking, Stopped, Sitting, ServoFault, Overheat, SelfCollision, EStop, SkillChanged. Edge-triggered. Hard safety reactions still happen inside the RT safety layer. |
| State | `JohnnyState` = immutable snapshot (raw readings + Posture/Motion/Health/ActiveSkill). `StateEstimator` builds it at 50 Hz inside the tick (orientation, q/dq by finite difference, foot contact, posture classification, alerts). Praneeth renamed it from "StateManager", because it observes and does not manage. |
| Skills | `Skill` subclasses: PolicySkill (omni_e1t, run_e1b, squat_e1, oneleg_e1, getup3_e1), KeyframeSkill (sit, scoot, gestures), Hold, Relax, SafeSit, EStop. Each declares the limb resources it uses, its preconditions, `canRun()` with reasons, and whether it can be interrupted. `SkillManager` is the facade: it allows parallel skills only when their resources don't overlap (RL policies drive all 18 joints), runs sequences through a transition graph, blends into the start pose, and switches only at safe moments. |
| RT loop | A hierarchical stage tree in `config/rt_loop.json`. Groups: input, sensing, estimation, control, safety, output, housekeeping. Every node has enabled, every_n_ticks, budget_us and params. Essential leaves (bus read/write, joint limits, rate limit, e-stop, battery cutoff, watchdogs) can never be disabled. Timing is kept per node. Two deviations johnny-core made, with reasons: (a) `drain_commands` is in its own `input/` group, so a command takes effect in the same tick; (b) `bus_read_slow` runs after `bus_write`, so its ~1.5 ms never delays obs→write. |
| Self-collision | **MuJoCo geometry only** (mj_kinematics + mj_collision on the commanded target pose, never mj_step), as the `safety/self_collision` stage. Scripted sources are blocked (held at the last safe target); RL policies only raise an alert. 28–33 µs on the Mac, Pi not measured yet. No live physics sim on the robot. See §4 for why not capsules. |
| Planner (local LLM on the Mac Studio) | A GoalManager in front of the SkillManager. Goals: skill / velocity / move_relative / wait / gesture, each with a lifecycle and status events. Authority, highest first: estop > Studio operator > planner > idle. Guards: trained-range clamps, mandatory timeouts, 5 submits/s, queue cap 16, 2 s heartbeat. Transports: WS **:8766** (role=planner) and the ROS 2 action `/johnny/execute_goal`; `/cmd_vel` → a 0.5 s velocity goal. Schema: ARCHITECTURE.md §10b. |
| ROS 2 | The core library is ROS-free. An optional `johnny_ros2` package (CMake `JOHNNY_ROS2`) publishes JointState, Imu, BatteryState and `/johnny/alerts`, and offers `/cmd_vel` plus the action server. ROS never runs the 50 Hz loop. Target: Jazzy. |
| Studio | Same JSON protocol on WS :8765 / UART; v2 is a superset of v1 (new: skill, velocity, estop, list_skills, log, service, loop_stats). |

## 2. Sim facts the core relies on (all verified with golden data)

- Policy tick 50 Hz. Order: `a = clip(mean, ±1)` → `a_f = 0.6a + 0.4a_f` → `desired = q_default + ref_offsets + scale·a_f`
  (scale 0.4 legs / 0.8 arms) → rate limit 4 rad/s vs the previous target → clip to ctrl range.
- `prev_action` = the raw clipped `a`. `heading_err = wrap(yaw − ref_yaw)`, with `ref_yaw += cmd_yaw·dt`.
  Reset: a_f = 0, prev_a = 0, target = q_default, phase = 0, ref_yaw = current yaw.
- The sim models no action latency. Joint velocity = true qvel + N(0, 0.1) in training; the robot uses a finite difference of positions, no low-pass.
- Gravity obs = (0,0,−1) at the rest pose. The gyro is in base_link axes (imu_site has no rotation). fwd_b ≈ (0,−1,0).
- Tilt while standing under the policy: mean 4°, max 9°. Walking: 4–18°. So fall > 50° is safe, and "upright" tests must allow about 20°.
- Policies must start from q_default + standing ref (arms down ±1.4 rad), never from the square pose.
- MJCF name quirk: `hip-yaw` = abduction (forward axis), `hip-roll` = vertical-axis yaw. The ref-gait sway really drives `hip-roll`.

## 3. Exports produced tonight (all in `rl/exports/`, regenerate with the scripts)

| Export | Script | Check | Result |
|---|---|---|---|
| `omni_e1t/`, `run_e1b/`, `squat_e1/`, `oneleg_e1/`: policy.json + weights.bin + golden.jsonl | `export_policy.py --run runs/X --out exports/X [--skill walk\|squat\|oneleg] [--schedule JSON]` | `verify_export.py exports/X` (numpy-only reference runtime, the template for the C++) | numpy ≤ 4e-7. **C++ runtime passes all 4** (action_mean 1.1e-6 in float32; the closed-loop replay reproduces obs_raw to 8e-7) |
| `kinematics/kinematics.json`: 71-body tree, sole polygons, 200 golden FK poses, COM | `export_kinematics.py` | `verify_kinematics.py` | 5e-15 m |
| `posture/posture.csv`: 10,367 labelled 50 Hz samples (Standing, Walking, Squatting, OneLeg, Sitting, Falling, Lying×3) | `export_posture_dataset.py` | stats in README.json | for the core's posture classifier |
| `collision/johnny_collision.xml` (absolute meshdir) + `collision/bundle/` (relative meshdir + the 71 STLs, 109 MB, copy to the Pi) + `collision_golden.json` (4,076 poses) | `export_collision_model.py` | C++: 0 link-pair mismatches, depth within 0.134 mm (MuJoCo 3.14 vs 3.15) | 1,040 excluded body pairs |

Notes:
- run_e1b's golden uses a fast-walk-only schedule; it falls if told to stand or go backward.
- `export_capsules.py` / `verify_capsules.py` are kept as a record of the rejected capsule approach. Its output was deleted.

## 4. Findings

1. **Capsules don't work for Johnny.** Fitted capsules (40, then 59 with k-means splitting, then per-pair thresholds) either missed real contacts on held-out poses or flagged most normal poses. The arms hang within millimetres of the hip brackets, and the feet pass 1.5 mm apart. Exact MuJoCo mesh collision takes 79 µs (Python) / 28 µs (C++) on the Mac, so it was used instead.
2. **Self-contact on the exact meshes, policy by policy** (posture-dataset poses):
   - omni_e1t (standing + walking, 5,025 poses): **0**
   - oneleg_e1: 0
   - lying/falling: 0
   - **squat_e1: 360/474 standing poses and 156/1,026 squatting poses.** The left/right elbow touches the hip-pitch bracket, by up to 6 mm.
   - sit script: elbows touch the torso by 0.4 mm (minor; a keyframe tweak later).

   At the reference pose the elbows clear by 32 mm. The contacts come from the policy's own arm residuals, which reach elbow ±0.8 rad, the full action scale. (An earlier message blamed omni_e1t's standing phase; that was wrong. Those were squat_e1's standing samples.)
3. **The retrain fix: squat_e1c.** See §5.

## 5. Training changes made tonight (johnny-rl code)

- `humanoid_env.py`: `self_collision="arms"` mode, contact-bit filtering so that arm links (jointed shoulder/elbow links) collide with the torso and legs, and everything collides with the floor. Legs and torso never collide with each other: the CAD brackets overlap there by design. About 15 % slower than off.
- `walk_env.py`: `arm_contact_w` plus `_arm_touch()`: a penalty per arm↔body contact, at most 3. Also used by `squat_env.py`.
- `train_walk.py`: `--self-collision [arms]` and `--arm-contact-w`. `train_squat.py`: `--self-collision arms` and `--arm-contact-w`.
- Run **squat_e1c**: fine-tuned from squat_e1, 6M steps, 12 envs, lr 1.5e-4, log_std −2.0, `--self-collision arms --arm-contact-w 1.0`.
  ```
  ../.mjvenv/bin/python train_squat.py --xml /Users/nagareddy/urdf/with-electronics/johnny_with_electronics/johnny_e1.xml \
    --envs 12 --steps 6000000 --run-name squat_e1c --lr 1.5e-4 --log-std-init -2.0 \
    --init-model runs/squat_e1/final_model.zip --init-stats runs/squat_e1/vecnormalize.pkl --self-collision arms --arm-contact-w 1.0
  ```
  Result: see §6.

## 6. squat_e1c result

**Passed. squat_e1c replaces squat_e1** (registry updated: `SIM2REAL_POLICIES.md`).

| | exact-mesh contact poses | worst depth | falls | knee @ depth 1.0 / 0.6 | max tilt |
|---|---|---|---|---|---|
| squat_e1 | 1244/3375 (36.9 %) | 6.1 mm | 0 | 1.45 / 0.87 rad | 1.6° |
| squat_e1c @2M | 0/3375 | 0 | 0 | 1.45 / 0.87 | 1.5° |
| **squat_e1c final (6M)** | **0/6750** | 0 | 0 | 1.45 / 0.87 | 1.5° (1.6° with obs noise) |

`squat_report.py` (with and without `--noise`): knee 83° at full depth (ref 83°), lowest COM 0.74 h0, no foot lifts, COM fore-aft ≤ 0.3 cm, 8.3 J per full cycle, 0 falls.
The training took 9.5 min at about 10.6k steps/s.
- Export: `exports/squat_e1c/` (verify_export PASS, 2e-7). Same obs/action interface as squat_e1, so the C++ side only swaps the folder.
- Check tool: `eval_squat_collision.py --run runs/squat_e1c` (runs the policy in the normal sim, collision off, and checks every pose against the exact meshes).


## 6b. Later sim answers for johnny-core (00:30–01:00)

**Walk ⇄ Run hand-over** (`eval_policy_switch.py --trials 30`; falls within 4 s of the switch):

| mode | walk→run | run→walk |
|---|---|---|
| baseline (no switch) | 0/30 | 0/30 |
| hot: a_f = 0, prev = 0, phase = 0 | 3/30 | 18/30 |
| hot + phase carried | 2/30 | 9/30 |
| hot + phase + a_f + prev carried | 2/30 | 12/30 |
| via standing | 4/30 | n/a (run_e1b can't stand) |
| speed-matched at 0.2 m/s, phase = 0 | 3/30 | 18/30 |
| **speed-matched at 0.2 m/s + phase carried** | **0/30** | **0/30** |

Rule given to the core: ramp to 0.2 m/s and hold 1.5 s, then switch with phase_new = phase_old (the cycle fraction), a_f = prev = 0, target = current target. Hold 0.2 for 1 s, then ramp. run_e1b must never be commanded below 0.2 or to stand.

**safe_sit** (squat_e1c reference at depth 1.0, position hold only, no policy):
- From a standing policy pose: 0/40 falls; ±0.2 BW pushes 0/80 falls (tilt ≤ 8.6°).
- Triggered mid-stride: 7–8/10 fall. With the walk policy commanded to stand for 1 s first: 0/30.

Rule: stop with the policy first, then crouch from the current target. Crouch immediately only if the policy can't run.

**New exports**
- `exports/getup3_e1/` (`export_getup.py`): keyframes + residual. obs 80; target = q_ref(t+dt) + res·a_f; rate limit 40 rad/s; retry ≤ 2. verify PASS 2.4e-7. The golden file has no retry rows.
- `exports/keyframes/sit.json`: the core's KeyframeSkill format, 5 frames. Replayed in sim it sits 10/10.

StandFromSit is the lie-back → roll → get-up chain, not a single script. The scoot scripts are not converted yet.

**Round 3 (≈01:00–01:30)**
- **StandFromSit = getup3_e1 entered from sitting.** No lie-back script is needed: the chest rule picks face-up, so it rolls over and then gets up. Nominal: 10/10 on the first attempt, 10.6 s. With servos ±20 % and obs noise: 19/20.
- **Scoot exports:**
  - `exports/keyframes/scoot_back.json`: 26 frames, 10.8 s, 4 cycles, −10…−13 cm.
  - `exports/keyframes/scoot_fwd.json`: 18 frames, 7.6 s, +16…+23 cm, yaw up to 9.5°.
  - Both were replayed from the files, seated 8/8. Steering asymmetry and the mirrored half-cycles are expanded into the frames.
- **Get-up golden with retries:** 4,507 rows, including a 2-retry success and a 2-retry FAILURE (physics perturbed to force them).
- **Foot-contact threshold:** the core found its geometric contact matches the sim only with a 2 mm threshold (swing height is 2 cm). I suggested hysteresis (down < 2 mm, up > 4 mm) plus servo load later.
- **The core now has (89/89 tests):** the ★ walk⇄run hand-over, stop-first safe_sit, GetUpSkill with a per-skill 40 rad/s limit, sit.json, FK foot contact (Walking 98.4 % agreement) and the posture classifier (99.67 % on posture.csv).

**Round 4 (≈01:10): LLM planner side**
- The core landed GoalManager v1 (92/92 tests): skill / velocity / move_relative / wait / gesture goals; lifecycle events with canRun reasons; clamps reported; authority; heartbeat; rate limit.
- `exports/planner/` contains:
  - `johnny_llm_tools.json`: 7 function tools generated from §10b.
  - `planner_bridge.py`: tool call → `goal_submit`/`goal_cancel`/`goal_list` on WS :8766, with the heartbeat. `--selftest` prints the messages; `--demo` drives the robot.
  - `SYSTEM_PROMPT.md`: the model's capabilities and rules.
- Not tested end to end: the core's :8766 transport isn't built yet.
- Open schema point: `scoot` + `direction` vs the registered names `scoot_back`/`scoot_fwd`.

**Round 5 (≈01:30): the core's planner WS :8766 and the servo guards**
- The core's :8766 transport is live. `planner_bridge.py --demo` passes end to end on `--mock` (stand → walk 2 s → turn 90° → sit). 100/100 tests.
  `johnny_status` now maps to `state_get`; a new `johnny_queue` maps to `goal_list`. Scoot takes `direction`. "wave" is not registered (there is no gesture keyframe yet).
- **Load/contact dataset:** `exports/loads/loads.csv` + `summary.json` (`export_load_dataset.py`). Findings sent to the core:
  1. **Overload |load| ≥ 0.9 for 1 s fires in normal skills.** oneleg's stance hip abduction saturates for 4.2 s; getup hips 1.6 s; sit arms 1.0 s. → Use per-skill overload profiles, and never ease targets during sit/getup.
  2. Arm-blocked vs free: load 0.52 vs 0.40 and tracking error 0.082 vs 0.062 rad. A weak signal; use a combined rule and re-tune on hardware.
  3. Walking into a wall: the feet and knees hit first, and all 3 runs fell within ~1 s. Load/IMU can't tell it from walking → need progress checks or a distance sensor.
  4. Bumps of 0.05–0.4 BW: accel magnitude is a poor detector (normal standing spikes are larger).
- Temperature is not simulated; RMS torque per joint per skill is given as the heating input.

**Round 6 (≈04:35–05:10): the guards applied, sysid, odometry, the planner token**
- The core applied all 4 load findings, with a C++ test that replays loads.csv. Per-skill GuardProfile in skills.json `guards`. Arm-blocked rule: err > 0.07 & |load| > 0.40 for 0.1 s, which caught 3/3 blocked runs and gave 0 false alarms on free swings. Bump detection is now tilt rate > 0.8 rad/s while still. 105/105 tests.
- **`fit_sysid.py`** (new): fits the sim servo model (kp, damping, armature, frictionloss, stall, speed, latency) to a `johnny-sysid/1` CSV, with the base fixed in the air and cross-entropy search (no scipy). `--selftest` uses synthetic logs:
  - one light joint (the elbow) can't identify kp/armature/latency apart;
  - 2 joints with ±0.6 rad steps recover kp 22.6 (true 24), stall 2.9 (2.6), speed 5.9 (5.5);
  - damping, friction and latency stay loose.
  → Asked the core for ±0.6 rad steps, ≥ 2 joints, separate goal-write/position-read timestamps, the start pose in the JSON, and a 3 s gravity-hold segment.
- **Odometry truth** added to loads.csv: base_v*_b, base_x/y_w, yaw_w, foot_contact_l/r, com_x/y_w. **Use the COM, not the base_link origin**: the origin is off-centre and circles while spinning, at −0.19 m/s while the COM moves 0.006.
  - COM truth: fwd 0.15 → 0.157, 0.2 → 0.181, run 0.3 → 0.319, back −0.12 → −0.095, side 0.06 → 0.033 (the policy undershoots backward and sideways).
  - The core's odometry is good forward. It reads 23 % low on run and 39 % low on backward, its lateral is 1.8× too high, and spin shows the origin artefact.
- `planner_bridge.py --token` / `$JOHNNY_PLANNER_TOKEN` (the core now supports a planner auth token).

**Round 7 (≈05:15): the core's odometry fixed, sysid v2**
- The core's odometry now uses sole centroid − COM, plus contact averaging and outlier rejection. Against COM truth: fwd 0.145/0.157, 0.170/0.181; back −0.094/−0.094; run 0.294/0.317; side 0.029/0.037; spin ≈ 0. The test tolerance is 0.025 fwd / 0.02 lat; 106/106 tests.
  It still can't detect a wall (it reads 0.09–0.11 m/s after contact).
- johnny-sysid/2: ±0.1/0.3/0.6 rad steps, several joints, t_write/ack/read_us timestamps, start pose and sign in the JSON, a 3 s static phase. 27 s per joint.
- `fit_sysid.py` reads v2 (multi-file shared fit, bus delay removed by the timestamps, static load calibration, train flags). It ran on the mock files.
- Confirmed by the core: q_mjcf = start_pose_mjcf_rad[joint] + sign·goal_rad (relative to start_ticks, servo direction); every .json has a "convention" field. The sysid how-to is in the johnny-core README. The static phase needs a pose with real gravity load (arm ~45° forward, or a leg on a stand).
- **First hardware step, needs the owner (pending):** run `johnny-sysid --joints right-arm-elbow,right-arm-pitch`, then `fit_sysid.py --csv …`, then retrain with the fitted flags if they differ much from kp 17 / damping 0.64.

## 7. Open items / what's needed from Praneeth

- The real `robot_config.json` is on the Pi (praneethpi4.local, which did not resolve from the Mac tonight). The core only has the placeholder (IDs 1–18, sign +1, zero 2048). Servo ID 12 is faulty and disabled by default.
- IMU mount rotation into base_link; FE-URT USB turnaround; return_delay = 0; PREEMPT_RT vs stock kernel jitter; e-stop GPIO.
- **Servo sysid** (asked the core for a tool): position steps and a chirp on one joint at ≥ 200 Hz. johnny-rl will then fit kp / damping / latency / backlash and retrain with randomisation. This is the most important sim2real step.
- Measure obs→write latency on the Pi. If it is above ~10 ms, retrain with latency randomisation.
- Johnny Studio session: confirm the real config schema with johnny-core and review protocol v2 (message queued).

## 8. Future work on the johnny-rl side

- Swap squat_e1 → squat_e1c in `SIM2REAL_POLICIES.md` and re-export, if e1c passes.
- Sit keyframe: move the elbows ~1 cm out (0.4 mm torso touch).
- Consider `--self-collision arms --arm-contact-w` for future omni/oneleg fine-tunes too (both already clean).
- Generate the LLM tool/function spec from the Goal schema (ARCHITECTURE.md §10b) once the GoalManager exists.
- `--sim` SIL mode: the C++ core against MuJoCo, using these exports.
- Posture dataset v2: more seeds, sensor noise, pushes.
- Get-up export done (getup3_e1). Still to do: an export for the 0.4 mm elbow fix of sit.json, and docking (walk back, sit, scoot, connector).
