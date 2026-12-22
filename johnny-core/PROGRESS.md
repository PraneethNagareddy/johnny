# johnny-core: progress log

Last update: 2026-12-22, 01:00 IST (night session with johnny-rl; Praneeth asleep).
The sim side's report is at `/Users/nagareddy/PycharmProjects/johnny-rl/rl/CORE_COLLAB_NIGHT_REPORT.md`
(exports, regeneration, sim facts, collision findings, squat retrain).

Note: this directory is **not a git repository**, so nothing is committed. Run `git init` when wanted
(`.gitignore` already exists).

## Done
**89/89 tests pass** (`./build/johnny-tests`, macOS):
- **STS protocol and bus:** packets, register table, sign-magnitude, status parser (noise, splits, checksums),
  sync read chunking ≤ 9, per-servo fallback, 5-miss back-off, mock with a wire-time model.
- **Joints:** `robot_config.json` loader (Studio schema + `disabled`), the tick↔rad math, the square-calibration
  check.
- **Sensors:** ICM-45686, INA226, Mahony; mocks.
- **OO classes:** Servo, Joint, Hand, Hip (abduction/yaw/pitch by physical axis), Leg, Imu (Gyro, Accelerometer),
  VoltageSensor, BatteryManager, TelemetryManager (console + CSV sinks), Robot.
- **AlertBus:** lock-free publish, a dispatcher, RAII subscriptions, edge triggers.
- **JohnnyState + StateEstimator v1:** q, FD dq, gravity, gyro, health edges, motion, timing fields; posture
  rules + debounce, **tuned on johnny-rl's posture.csv: 99.67 % overall**, every class 100 % except Standing
  98.0 %. Falling and LyingSide were added.
- **Stage tree:** the 50 Hz ControlLoop as a hierarchical stage tree (`config/rt_loop.json`): inheritance,
  essentials that always run, per-node stats, an OverrunRisk alert.
- **Safety** as separate leaves: watchdogs, estop, fall, battery cutoff, rate limit, clamp.
- **Policy runtime:** the built-in MLP. Golden replay passes for omni_e1t, run_e1b, squat_e1, **squat_e1c** and
  oneleg_e1 (worst stage error 1.1e-6, closed-loop q_target 3e-7).
- **Skills** (`src/skills`):
  - Skill base, PolicySkill (Walk, Run, Squat → squat_e1c, OneLeg), KeyframeSkill, Hold, Relax, SafeSit, EStop.
  - SkillManager: resources and parallelism, preconditions/canRun reasons, the transition-graph BFS,
    safe-moment switching, alert reactions, velocity decay, per-skill ctrl-range clamp and fall flag.
  - `config/skills.json`; `johnny-core --skills config/skills.json --skill walk --vx 0.1` runs on the mock.
  - **Walk ⇄ Run hand-over:** speed-matched, with the phase carried (johnny-rl sim: 0/30 falls each way).
  - **safe_sit:** stops the policy first, then crouches from the target.
  - **GetUpSkill** (getup3_e1): golden PASS; 40 rad/s per-skill rate limit; retries.
  - The sit keyframe (johnny-rl `keyframes/sit.json`) is registered.
- **FK + foot contact + COM** (`src/kinematics`, stage `estimation/foot_contact`, `--kinematics`):
  - FK golden: 200 poses at 5e-15.
  - Geometric contact vs sim truth: ≥ 98.4 % in every upright class.
- **Self-collision:** MuJoCo SelfCollisionChecker. The golden has 4076 poses with 0 pair mismatches and depth
  within 0.134 mm (3.14 vs 3.15). The stage blocks scripted sources and only alerts for policies, with one alert
  per source entry.
- **Apps:** `johnny-core` (mock or real, `--rt-config`, `--collision-model`, `--log`) and `johnny-bus-bench`.

**Measured (Mac, mock bus with a wire model; the Pi numbers are still missing):**

| what | value |
|---|---|
| fast sync read, 18 servos | 2.34–2.47 ms |
| full bus cycle incl. slow read | 3.86 ms (19.5 % of 20 ms) |
| tick mean / p99 | 4.1 / 4.1 ms (macOS scheduler jitter on the period: p99 ~27 ms, not representative) |
| obs→write | ~12 µs |
| policy step | 36–42 µs |
| collision check / stage | 28 µs / 33 µs (43 µs mean while walking) |
| skill_step while walking (omni_e1t) | 92 µs mean, 260 µs p99 (includes the torque-on write at entry) |
| overruns | 0 |

## In progress / next
1. ~~StandFromSit~~ (= getup from Sitting) ✓; ~~Scoot~~ ✓; ~~servo temperature / overload guards~~ ✓;
   ~~GoalManager + planner WS :8766~~ ✓ (2026-12-22).
2. ~~UnexpectedContact stage~~ v1 ✓ (alert-only). Tune all guard / contact thresholds on the robot.
3. ~~Studio protocol v2 server~~ ✓ on the mock (2026-12-22, approved); robot run + dock UART next. (`loop_stats` ✓ on the planner port; `johnny-sysid` ✓ on the mock, run on the robot when the Pi is back.)
4. ROS 2 package (last).

## Known issues
- The Mac links MuJoCo 3.14.0 (johnny-rl's .venv2 wheel) while the goldens came from 3.15: a depth difference of
  0.13 mm, with a 0.5 mm test tolerance.
- The ICM-45686 ODR register code (0x08) is copied from Studio and not verified against the datasheet.
- `tests/data/robot_config.json` is Studio's placeholder (IDs in order, sign +1, zero 2048), not the real robot.
- **Collision status of the policies:** omni_e1t, oneleg_e1 and squat_e1c are all collision-clean on the exact
  meshes (squat_e1c: 0/6750 poses; squat_e1 had 36.9 %). The sit keyframe script still has a 0.4 mm elbow–torso
  touch, so expect one SelfCollision alert during sit until johnny-rl tweaks it.
- The get-up retry path is not covered by johnny-rl's golden (all of its episodes stood up first try). It is
  tested only on the mock.
- A leg servo fault mid-stride crouches at once. johnny-rl's sim shows a mid-stride crouch falls 7–8/10; the
  alternative (keep the policy running on a faulty leg) is judged worse. Open question for Praneeth.
- Real-hardware drivers (serial at 1 Mbaud, I2C) are untested: there has been no Pi access yet.

## Decisions and why
| decision | reason |
|---|---|
| Built-in float32 MLP, **no ONNX** | Tiny nets (66→256→256→128→18). No dependency, ~40 µs; golden to 1e-6. |
| Sync-read chunks ≤ 9 | Studio measured lost replies with 17 servos in one request; ≤ 14 never lost any. |
| Goal writes position only; acc 41 = 0, speed 46 = 0 | Matches the sim actuator (no ramp, no speed cap). 46 = 0 still needs a HW check. |
| FD velocity, no low-pass (2-tap avg at most) | Matches the obs that the policies were trained on. |
| heading_err = wrap(yaw − ref_yaw) | Sign checked against the golden data (johnny-rl review). |
| Start pose = min-jerk ~1.5 s into q_default + ref_offsets(standing), tilt < 5° | Policies were never trained from the square or gesture poses. |
| Safety clamp = the policy's ctrl range for policy skills | Same as the sim; the config limits are wider. |
| Rate limit before clamp | Sim order. |
| Per-skill fall flag | GetUp, Sit and Scoot are tilted on purpose. |
| **MuJoCo meshes, not capsules**, for self-collision | Capsules (59, k-means) missed real contacts or flagged normal poses: the arms are millimetres from the hip brackets. Exact meshes are fast enough (28 µs Mac). |
| Self-collision blocks scripted motion, alert-only for RL | Blocking a policy mid-stride causes a fall. |
| One SelfCollision alert per source entry, plus a count | Avoids spamming alerts while squat_e1 stands. |
| Walk ⇄ Run = speed-matched (0.2) + phase carried | johnny-rl tested 6 variants × 30 trials; only this one has 0 falls both ways. |
| run_e1b never below 0.2 or stopped | It was trained fast-forward only; stopping from run = run → walk → stand. |
| safe_sit: stop the policy first, crouch from the target | Sim: a crouch from mid-stride falls 7–8/10, after stopping 0/30; from the measured pose with the arms elsewhere it fell. |
| Per-skill safety rate limit | Get-up needs 40 rad/s for the arm throw; the 4 rad/s default would break it. |
| Foot contact threshold 2 mm | The sim swing foot lifts only ~2 cm; at 8 mm walking accuracy was 77 %, at 2 mm 98.4 %. |
| squat_e1c replaces squat_e1 | Collision-aware retrain: same interface, 0 self-contacts, the same squat quality. |
| Posture thresholds from labelled sim data, not guesses | The first guesses (squat knee 0.9, one-leg 0.6, moving 0.6) misclassified half the squats and slow walking. |
| Requests wait while the posture is Unknown | At startup the classifier needs 0.2 s; planning from Unknown would reject or plan blind. |
| A finished or failed skill hands its limbs to Hold | The robot must never go limp, or keep its last target unattended, between skills. |
| Hierarchical stage tree; essentials ignore config | Praneeth's design; safety can never be configured off. |
| `drain_commands` in `input/` first; `bus_read_slow` after the write | Same-tick commands; slow read doesn't add obs→write latency. (Told to Praneeth via johnny-rl.) |
| Safety reactions in the RT layer; alerts only notify | A reaction can't wait on the dispatcher thread. |
| Core library ROS-free; ROS 2 as a thin optional node | The RT loop never depends on DDS or rclcpp. |
| Planner submits Goals only | An LLM must never produce joint targets or register writes. |
| Seqlock for snapshots, an MPSC queue for streams | No locks or allocation in the RT thread. |

## Needed from Praneeth / hardware
- **Pi access** (praneethpi4.local did not resolve). Then:
  - the real `~/johnny-agent/robot_config.json` (map, signs, square calibration). **Ask before copying it into the repo.**
  - FE-URT timing with `johnny-bus-bench` (stop johnny-agent first; OK needed).
  - the PREEMPT_RT vs stock kernel jitter test; isolcpus and governor changes (they need a reboot, so OK needed).
- **IMU mount rotation** (`imu.mount_rpy_deg`) and the ODR code.
- **Servo ID 12** is faulty and jams the bus: replace it, or keep it disabled.
- Confirm goal speed 46 = 0 means unlimited on this firmware.
- **sysid runs** on one servo (steps/chirp, regs 21–23), for johnny-rl's actuator model.
- **OK to replace `johnny_agent.py`** with johnny-core speaking the same protocol (gates M4).
- ROS 2 distro and OS on the Pi (Jazzy planned; Ubuntu 24.04 vs Pi OS).
- E-stop GPIO pin, if a hardware e-stop is wanted.

## 2026-12-22 ~01:30 IST — GoalManager + planner WS
- `src/goals/goal_manager.*`: Goal queue (skill/velocity/move_relative/wait/gesture), lifecycle events, clamps, authority, heartbeat, rate limit, `after` deps, `scoot`+direction alias. `SkillStatus` seqlock + `Command::req_id`.
- `src/net/ws_server.*`: dependency-free RFC 6455 server/client. `src/goals/planner_server.*`: :8766 (hello, ping, goal_submit/cancel/clear/list/get, state_get).
- App: `--planner 8766`. johnny-rl `planner_bridge.py --demo` vs `--mock`: stand ✓, walk 2 s ✓, turn 90° ✓ (mock IMU now turns at the commanded yaw rate), sit ✓.
- StandFromSit = getup from Sitting; scoot_back/scoot_fwd registered (cycle-boundary exit); getup golden retries replayed; foot-contact hysteresis (release 3 mm).
- Fix: zero velocity no longer cancels a policy's Stopping phase.
- Tests: 95/95 (+ WS handshake/frames/broadcast, planner messages over the wire). ARCHITECTURE §10b "As built" added.

## 2026-12-22 ~04:30 IST — servo guards
- `src/control/servo_guard.*` + stages `safety/servo_temperature_guard`, `safety/servo_overload_guard` (enabled in
  config/rt_loop.json). Hot leg → SkillManager stop-first + safe_sit; hot arm ≥ 67 °C → limp; sustained overload →
  alert, scripted targets eased to ±0.05 rad of measured. New AlertType `ServoOverload`, flags bits 11/12.
- Mock fix: speed-limited motion reported as 25 % load instead of a stall (found because the guard eased a blend).
- Tests 98/98.
- UnexpectedContact v1 (`src/robot/contact_detector.*`), alert-only; mock load model made continuous (±25 % from
  error, stalls only via external_load). Mock walk / squat / sit: no false contact / overload alerts. Tests 100/100.

## 2026-12-22 ~05:00 IST — data-driven guards, sysid, loop_stats
- johnny-rl loads dataset: overload 0.9/1 s fired in oneleg / getup / sit → per-skill `GuardProfile` (ease / alert /
  off, duration, arm_contact) from `Skill::guard_profile()` + skills.json `"guards"`; alert cooldown 10 s.
- UnexpectedContact rules replaced: blocked = err > 0.07 & load > 0.40 for 0.1 s (gated on free arms); bump = tilt
  rate > 0.8 rad/s while still; load-jump rule dropped. `Contact.ReplayLoadsDataset` replays the CSV: 3/3 blocked
  swings caught, 0 false blocked / bump alerts in the still scenarios.
- `johnny-sysid` (steps + chirp, 200 Hz, CSV + JSON), `loop_stats` on :8766. Tests 104/104.
- Leg odometry (stance-foot FK) in the foot_contact stage → odom_* in JohnnyState / state_get. Verified on loads.csv
  for standing and forward walking only; doesn't detect the wall before the fall. Fixed: GetUp left PolicySkill's
  command uninitialized in set_params; duplicate rpath warning. Tests 105/105, build warning-free.
- Planner port auth: optional shared token (`--planner-token` / `JOHNNY_PLANNER_TOKEN`). Tests 106/106.
- `tools/pi_acceptance.sh`: M2 measurements in one run (tests, bus bench, 10 min monitor loop), monitor-only.

## 2026-12-22 ~05:15 IST — odometry vs truth, sysid v2
- Leg odometry now tracks the COM (not the base origin), averages the contact feet, rejects contact-switch spikes;
  all omni / run scenarios within 0.025 m/s of johnny-rl's COM truth (test asserts it).
- `johnny-sysid` format 2 (johnny-rl fitter requests): ±0.6 rad steps, multi-joint by name (`--joints`, `--config`),
  3 s static hold, t_write / t_ack / t_read per sample, joint + id + 18-joint start pose in the JSON.
- Tests 106/106, warning-free.
- johnny-rl's `rl/fit_sysid.py` reads johnny-sysid/2 unchanged (mock files: bus ack 0.31 ms, read 0.45 ms). Convention
  recorded in each JSON; README "Sysid how-to" (static hold needs a real gravity load: arm-pitch ~0.7 rad from hanging).
- Night summary from johnny-rl: `~/PycharmProjects/johnny-rl/rl/CORE_COLLAB_NIGHT_REPORT.md`.

## 2026-12-22 evening — first real-robot walk attempt (hand-held): two fixes
- **False overheat.** One slow reply said 62 C on right-ankle-pitch (joint 16, id 2). Before and after, it read 34 C. The guard
  had no debounce, so the robot sat down. Fixed in two places:
  - `Servo::applySlow` drops a whole slow reply if its temperature is > 100 C or jumps > 5 C from the last accepted value
    (load and status come from the same frame and are just as suspect). A real, persistent step is still accepted after 3
    replies that agree with each other.
  - Dropped replies are counted per joint (`JohnnyState::slow_errors`), with one Info alert per joint ("slow read dropped").
  - `ServoGuard::temperature` acts only after `confirm_reads` (default 3, settable in rt_loop.json) consecutive new slow-read
    samples at or over the limit. Ticks with no new sample don't count.
  - The CSV log now has `temp0..17`, `status0..17` and `slowerr0..17`.
- **Root cause search:** no deterministic misattribution path was found. Each reply is checksum-checked, matched by servo ID,
  and its length must equal the request's (fast 4 B vs slow 11 B), so a stray fast reply can't land in the slow block. The
  register offsets are right (63 = temp at offset 3 of 60..70), and the buffers are per call. Remaining suspects:
  - a corrupted frame that passes the 8-bit checksum (1 in 256);
  - a second process on the same tty (johnny-agent still polling);
  - a genuine glitch from the servo.

  The new slowerr columns will tell these apart next time.
- **No auto get-up chain.** A limp robot held by hand was classified `squatting`, so the plan was safe_sit -> getup -> walk.
  `--no-chain`, or skills.json `"allow_transition_chains": false`, now rejects a request whose posture precondition doesn't
  hold right now, and gives the chain it would have run. Run is also rejected unless walk is already running. Alert
  reactions (relax, safe_sit) still fire.
- Tests 109/109 (MuJoCo off: 107/107), warning-free (gtest's own char8_t warning aside).

## 2026-12-22 late — M4: Studio protocol server (johnny-core replaces johnny-agent on the bus)
- `johnny-core --studio 8765` speaks johnny-agent's protocol: hello, 20 Hz telemetry in the same shape plus a
  `core` block, and every agent command. Studio needs no change. See ARCHITECTURE.md §13 for the design:
  - OperatorSource for motion, through all the safety stages
  - `ControlLoop::acquire_bus()`, a service window, for the register and calibration tools
  - authority: refused while a skill runs; stop and torque-off always win
  - v2: skill, velocity, estop, clear_faults, loop_stats
- Calibration keeps the agent's square-pose and remap rules. A sign flip no longer mirrors min/max. The config
  file is backed up once per session and written through a .tmp file.
- `tools/studio_protocol_test.py`: 36/36 against `--mock --studio`, 0 overruns. The C++ tests are 113/113
  (MuJoCo off: 111/111), warning-free.
- Left: the dock UART transport, smoke_ui.py, the robot run, and the Studio mock-port clash (:8766 = planner;
  proposed Studio `MOCK_PORT = 8767`).
