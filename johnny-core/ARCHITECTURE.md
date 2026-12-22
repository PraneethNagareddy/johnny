# johnny-core: on-robot architecture (v0.4, 2026-12-22)

Status of every section is marked: **[built]** = code + tests in this repo, **[planned]** = agreed design, not
coded yet. Inputs: the johnny-rl session (sim/policy), Praneeth (class names, alerts, ROS 2, skills, collision,
configurable RT stages), and `~/PycharmProjects/johnny-studio/agent/` (protocol, STS code, robot_config.json).

Repo: `/Users/nagareddy/CLionProjects/johnny-core`. Build/test: §14.

---

## 1. Decisions in one screen

| Topic | Decision |
|---|---|
| Language / build | C++20, CMake, a library `libjohnny` plus apps `johnny-core` and `johnny-bus-bench`. GoogleTest. Native build on the Pi 4B (aarch64) or cross-build with `cmake/aarch64-linux-gnu.cmake`. **[built]** |
| Hardware abstraction | `SerialPort`, `I2cDevice`, `ImuDevice` and `PowerDevice` interfaces. Real drivers plus byte-level mocks, so everything runs on the Mac (`--mock`). **[built]** |
| Processes | One process owns the servo bus, I2C and the network, because only one owner can drive the bus. The Studio protocol stays as it is (§13); **replacing `johnny_agent.py` needs Praneeth's OK first**. |
| RT loop | 50 Hz, SCHED_FIFO on isolated CPU 3, absolute `clock_nanosleep`. A **tree of named stages** (groups → leaves, run depth-first); essential leaves are fixed in code, everything else is switchable per node from `config/rt_loop.json` (§4). **[built]** |
| Servo bus | One SYNC_READ (pos+speed) and one SYNC_WRITE (goal) per tick, plus a round-robin slow read. Sync reads are chunked at ≤ 9 servos, because the real FE-URT lost replies at 17. **[built]** |
| IMU | 400 Hz thread: ICM-45686 → mount rotation → gyro bias → Mahony → seqlock. **[built]** |
| State | `StateEstimator` builds an immutable `JohnnyState` inside the tick, after the bus read and before the skill step. **[built]** (v1, without foot contact) |
| Policy | Built-in float32 MLP, no ONNX. Loads johnny-rl's `johnny-policy/1` export. **Golden PASS on omni_e1t, run_e1b, squat_e1, oneleg_e1** (§8). **[built]** |
| Skills | `Skill` subclasses behind the `SkillManager` facade, with resources, preconditions, a transition graph, safe-moment switching and alert reactions (§9). **[built]** (no GetUp policy yet) |
| Safety | A stage group after the target source that nothing bypasses: watchdogs, e-stop, fall → torque off, battery cutoff, rate limit, ctrl-range clamp, and **exact MuJoCo mesh self-collision** of the target pose (§10). **[built]** |
| Alerts | System-wide `AlertBus`: lock-free publish, a dispatcher thread, RAII subscriptions, edge-triggered producers (§11). **[built]** |
| Telemetry | `TelemetryManager`: lock-free queue from the RT thread, a sink thread; console and CSV sinks. **[built]** Studio WS and ROS 2 sinks are next. |
| Planner | A local LLM (Mac Studio) submits **Goals** to a `GoalManager` in front of the SkillManager, over WS :8766 or a ROS 2 action (§10b). It never sends joint targets. **[planned, schema fixed]** |
| ROS 2 | Optional `johnny_ros2` package (Jazzy) behind `JOHNNY_ROS2`, a thin adapter that never runs the loop (§13). **[planned]** |

---

## 2. Threads

| Thread | Sched | Rate | Owns |
|---|---|---|---|
| `rt_loop` | FIFO 80, CPU 3 | 50 Hz | serial bus, Safety, StateEstimator, TargetSource / SkillManager |
| `imu` | FIFO 70, CPU 2 | 400 Hz | ICM-45686 over I2C, Mahony → `Seqlock<ImuState>` |
| `battery` | OTHER | 10 Hz | INA226 over I2C, BatteryManager → `Seqlock<BatteryStatus>`, battery alerts |
| `alerts` | OTHER | on demand | AlertBus dispatcher (calls the subscribers) |
| `telemetry` | OTHER | on demand | drains the `JohnnyState` queue and alerts into the sinks |
| `studio` (+ worker, gesture) | OTHER | 20 Hz telemetry | Studio WebSocket :8765 (UART: phase 2), §13 |
| `planner` | OTHER | ~50 Hz | planner WebSocket :8766 → GoalManager (§10b) |
| `ros2` **[planned]** | OTHER | — | rclcpp executor (in the separate `johnny_ros2` node) |

The RT thread never takes a lock and never allocates per tick. Data crosses threads only through
`Seqlock<T>` (one writer, many readers), `MpscQueue<T>` (bounded and lock-free; a full queue drops and counts)
and the command queue. Host setup (to be added to `install_pi.sh`): PREEMPT_RT or stock kernel (measure first),
`isolcpus=3 nohz_full=3 rcu_nocbs=3`, governor `performance`, I2C at 400 kHz, systemd `LimitRTPRIO`/`LimitMEMLOCK`.

---

## 3. Class structure **[built unless marked]**

```
Robot ─────────────────────────────────────────────────────────────── (src/robot/robot.h)
 ├─ AlertBus                      publish()/subscribe(): lock-free queue, dispatcher thread
 ├─ StsBus ── SerialPort          (PosixSerialPort | MockStsPort)
 ├─ Joint[18] (MJCF order) ─ Servo  each Joint = Servo + JointConfig (sign, zero_ticks, square, limits)
 │     JointArray joints()        std::array<Joint*,18>, the policy runtime's view
 ├─ Hand[2]  { roll(), pitch(), elbow() }
 ├─ Leg[2]   { Hip{ abduction() = MJCF "hip-yaw", yaw() = MJCF "hip-roll", pitch() }, knee(), anklePitch(), ankleRoll() }
 ├─ JointBus                      the batching layer: readFast / writeTargets / readSlow / setTorque
 ├─ Imu ── ImuDevice              (Icm45686 | MockImu); Gyro, Accelerometer views; Mahony estimator
 ├─ VoltageSensor ── PowerDevice  (Ina226 | MockPower)
 ├─ BatteryManager                level %, charging, low/critical with hysteresis → alerts
 ├─ StateEstimator → JohnnyState  per-tick snapshot: raw + Posture / Motion / Health + timing
 └─ TelemetryManager → sinks      ConsoleSink, CsvLogSink, [planned] StudioSink, Ros2 bridge

ControlLoop ─ Pipeline of IStage ─ Safety ─ TargetSource  (Monitor | Hold | [planned] SkillManager)
policy::PolicyExport / PolicyRuntime  (src/policy): obs builder, normalizer, Mlp, RefGait, squat/oneleg state
SkillManager ─ Skill { PolicySkill{Walk, Run, Squat, OneLeg, [planned] GetUp}, KeyframeSkill, Hold, Relax, SafeSit, EStop }  (src/skills)
SelfCollisionChecker (MuJoCo mj_kinematics + mj_collision on johnny_collision.xml, optional JOHNNY_MUJOCO)
[planned] GoalManager ─ Goal queue (planner / Studio / ROS 2 front ends) → SkillManager
```


```mermaid
classDiagram
  direction LR
  class Robot { +joints() JointArray; +leg(Side) Leg; +hand(Side) Hand; +imu() Imu; +battery() BatteryManager; +alerts() AlertBus; +telemetry() TelemetryManager; +start(); +stop() }
  class Servo { id; position_ticks; speed; load; voltage; temp; status; online(); fault(); setTorque() }
  class Joint { name; sign; zero_ticks; limits; position(); velocity(); load(); setTarget(q); calibrated(); enabled() }
  class Hand { roll(); pitch(); elbow() }
  class Hip { abduction(); yaw(); pitch() }
  class Leg { hip() Hip; knee(); anklePitch(); ankleRoll(); joints() }
  class JointBus { readFast(); readSlow(n); writeTargets(mask); setTorque(on, mask); prepareForControl() }
  class StsBus { ping(); read(); write(); sync_read(); sync_write(); scan() }
  class Imu { gyro() Gyro; accelerometer() Accelerometer; state() ImuState; calibrate(s) }
  class Gyro { rate(); bias() }
  class Accelerometer { specificForce() }
  class VoltageSensor { reading() PowerReading }
  class BatteryManager { isDischarging(); isCharging(); batteryLevelEstimate(); isLowBattery(); isCriticallyLowBattery() }
  class AlertBus { publish(Alert); subscribe(filter, cb) Subscription }
  class StateEstimator { estimate_core(Inputs); update_posture(dt); publish(); current() JohnnyState }
  class JohnnyState { q; dq; imu; battery; posture; motion; health; timing }
  class TelemetryManager { push(JohnnyState); addSink() }
  class ControlLoop { tick(); run(); post(Command); configure(RtLoopConfig); loop_stats() }
  class Pipeline { group(); add(IStage); configure(tree); run(); table() }
  class IStage { <<interface>> name(); essential(); run(TickContext) }
  class Safety { watchdogs(); fall_detect(); battery_cutoff(); rate_limit(); joint_limits() }
  class SelfCollisionChecker { check(q) int; hits() }
  class TargetSource { <<interface>> enter(); step(); learned() }
  class SkillManager { request(skill, params) Result; active(); names() }
  class Skill { <<abstract>> resources(); preconditions(); canRun(); enter(); step(); done(); exit() }
  class PolicySkill { PolicyRuntime }
  class KeyframeSkill
  class GoalManager { <<planned>> submit(Goal); cancel(id); list() }
  Robot *-- "18" Joint
  Joint *-- Servo
  Robot *-- "2" Hand
  Robot *-- "2" Leg
  Leg *-- Hip
  Hand o-- Joint
  Leg o-- Joint
  Robot *-- JointBus
  JointBus --> StsBus
  Robot *-- Imu
  Imu *-- Gyro
  Imu *-- Accelerometer
  Robot *-- VoltageSensor
  Robot *-- BatteryManager
  BatteryManager --> VoltageSensor
  Robot *-- AlertBus
  Robot *-- StateEstimator
  StateEstimator --> JohnnyState
  Robot *-- TelemetryManager
  ControlLoop --> Robot
  ControlLoop *-- Pipeline
  Pipeline o-- IStage
  ControlLoop *-- Safety
  ControlLoop --> SelfCollisionChecker
  ControlLoop --> TargetSource
  SkillManager ..|> TargetSource
  SkillManager o-- Skill
  PolicySkill --|> Skill
  KeyframeSkill --|> Skill
  GoalManager --> SkillManager
  BatteryManager ..> AlertBus : alerts
  StateEstimator ..> AlertBus : alerts
  SkillManager ..> AlertBus : subscribes
```

Responsibilities are split three ways: **StateEstimator** estimates and interprets (it never changes the robot),
**TelemetryManager** transports, **SkillManager** decides and acts.

Files: `src/core` (clock, rt, seqlock, mpsc_queue, args), `src/hw` (serial, i2c), `src/bus` (STS protocol, bus,
mock), `src/joints` (config + calibration math), `src/sensors` (ICM-45686, INA226, Mahony, mocks), `src/robot`
(the classes above), `src/control` (pipeline, rate loop, safety, control loop, rt config), `src/policy`,
`src/alerts`.

---

## 4. The 50 Hz tick: a configurable stage tree **[built]**

Praneeth's design. The tick is a **tree**: a node is a group (it has children) or a stage (a leaf,
`IStage { name(); essential(); implemented(); configure(params); run(TickContext&); }`). It runs depth-first.

- Every node may set `enabled`, `every_n_ticks`, `budget_us` and `params`.
- `every_n_ticks` and `params` **inherit** from the parent unless overridden (params merge like a JSON merge-patch).
- Effective enabled = parent.enabled AND self.enabled. **Essential (E) leaves always run, every tick**, so
  disabling `safety` turns off only its optional children (collision, temperature guard ...), never joint_limits,
  estop or battery_cutoff. The config is told so with a warning.
- Planned leaves are in the tree (shown as `planned`) so the table is the whole overview; they never run.
- Timing (last / mean / p99 / max, 10 µs bins) and counts (runs, skips, over-budget) are kept **per node**, so the
  table shows group totals as well as leaves: `safety/ 35.9 µs (self_collision 33.3)`.
- Unknown node names are warned about and ignored. Reload only in Idle (startup today).

| path | E | what | Mac mock (mean) |
|---|---|---|---|
| `input/drain_commands` | E | Studio / planner / ROS commands (lock-free queue) | <1 µs |
| `sensing/bus_read_fast` | E | SYNC_READ 56..59, all enabled servos; sets **t_obs** | 2.47 ms (18 servos, 2 chunks; wire model) |
| `sensing/imu_snapshot` | E | latest ImuState + BatteryStatus (seqlocks) | <1 µs |
| `estimation/core` | E | q, dq (FD), gravity, gyro, joint / IMU health edges, motion, health | <1 µs |
| `estimation/foot_contact` | – | FK (`kinematics.json`) → sole heights along gravity → contact L/R + confidence, COM, COM height (`--kinematics`) | 5 µs |
| `estimation/posture_classify` | – | Posture + 0.2 s debounce + posture alerts | <1 µs |
| `estimation/unexpected_contact` | – | **planned:** load spike / tracking error + IMU jolt → alert | |
| `control/skill_step` | E | TargetSource / SkillManager (policy step ≈ 40 µs on the Mac) | |
| `safety/watchdogs` | E | IMU and power freshness, tilt | <1 µs |
| `safety/estop` | E | latched e-stop | <1 µs |
| `safety/fall_detect` | – | tilt > 50° for 60 ms → latch → torque off after 0.3 s (also off per skill) | <1 µs |
| `safety/battery_cutoff` | E | warn / critical flags; cutoff < 9.6 V for 1 s → torque off | <1 µs |
| `safety/servo_temperature_guard` | – | **planned** | |
| `safety/servo_overload_guard` | – | **planned** | |
| `safety/rate_limit` | E | ≤ 4 rad/s against the previous target (before the clamp, as in the sim) | <1 µs |
| `safety/joint_limits` | E | clamp to config limits or the policy's ctrl range | <1 µs |
| `safety/self_collision` | – | exact MuJoCo mesh check of the target pose (§10); `mode_policy` / `mode_scripted` | 33 µs (Mac), Pi TODO |
| `output/bus_write` | E | SYNC_WRITE goal 42 (or torque off); sets **t_write** | ~10 µs (no reply) |
| `output/publish_state` | E | JohnnyState + timing → seqlock | <1 µs |
| `housekeeping/bus_read_slow` | – | SYNC_READ 60..70, `params.servos_per_tick` (3) round robin, after the write | 1.5 ms |
| `housekeeping/log_frame` | – | JohnnyState → TelemetryManager queue | <1 µs |

The tree has the groups the peer proposed, except two choices:
- `drain_commands` is its own `input/` group at the front, so a command takes effect in the same tick.
- The slow read runs under `housekeeping/`, **after** the write. Its 1.5 ms then never adds to the obs→write
  latency. Its fields (`load`, `voltage`, `temperature`, `status`, `current`) are params, not separate stages:
  they come from one register block, so splitting them would not save bus time.

`config/rt_loop.json` (loaded with `--rt-config`), abridged:
```jsonc
{ "hz": 50, "overrun_risk_fraction": 0.8,
  "rt_loop": { "name": "rt_loop", "children": [
    { "name": "safety", "enabled": true, "budget_us": 1000, "children": [
      { "name": "fall_detect", "enabled": true },
      { "name": "self_collision", "enabled": true, "every_n_ticks": 1, "budget_us": 700,
        "params": { "mode_policy": "alert", "mode_scripted": "block", "margin_m": 0.0 } } ] },
    { "name": "housekeeping", "every_n_ticks": 1, "children": [
      { "name": "bus_read_slow", "params": { "servos_per_tick": 3 } } ] } ] },
  "threads": { "imu": {"enabled": true, "rate_hz": 400}, "battery": {"rate_hz": 10}, "alerts": {}, "telemetry": {},
               "net": {"enabled": false}, "planner": {"enabled": false}, "ros2_bridge": {"enabled": false} } }
```
Reporting:
- At startup: `RT loop: 21 stages, 17 enabled, budget 20 ms`.
- The indented per-node table, on exit and from `ControlLoop::loop_stats()` (the `loop_stats` command: `LoopStats::to_json()`, served on the planner port now and on Studio v2 later).
- A `LoopStats` snapshot (≤ 48 nodes, plain data) every 250 ticks, for telemetry.

**Guard:** if the p99 tick goes over 80 % of the period within a 5 s window, the loop raises `OverrunRisk`
naming the heaviest optional leaves. It never auto-disables a stage. Three consecutive overruns raise `Overrun`.
`obs→write` (t_write − t_obs) is logged per tick: about 12 µs on the mock. Mac mock tick: mean 4.1 ms, p99 4.1 ms
of 20 ms. **The real FE-URT numbers are still to be measured on the Pi with `johnny-bus-bench`.**

## 5. Servo bus **[built]**

`sts::StsBus` is a port of Studio's `sts.py`: the same packets, register table, sign-magnitude encoding and EEPROM
unlock/lock. The tests reuse Studio's packet vectors (checked against the Feetech manual).

- **Sync read chunking:** at most 9 servos per SYNC_READ. Studio measured on 2026-12-20 that one 17-servo request
  lost the last replies in 30–70 % of reads, while chunks of 14 or fewer never did.
- **Deadline:** 3 ms + 0.3 ms per reply. A missing servo leaves a gap, not a stop. Stray late replies are skipped.
- **Back-off:** after 5 misses in a row, a servo is polled once a second only, so a dead servo does not cost a
  timeout every tick.
- **Fallback:** `use_sync_read=false` sends one READ per servo.
- **Goal writes carry position only** (reg 42). On entering control, acc 41 = 0 and goal speed 46 = 0, which
  means no ramp and no speed cap, matching the sim. **[HW?]** Confirm that 46 = 0 really means unlimited on this firmware.
- Budget at 1 Mbaud (10 µs/byte): write 62 B ≈ 0.6 ms; fast read 26 B request + 18 × 10 B replies ≈ 2.1 ms; plus
  USB turnaround per chunk.
- `johnny-bus-bench` measures the read / write / slow / full-cycle percentiles and the missing replies. It also
  dumps per-servo return delay (7), P/D/I (21–23), acc (41), goal speed (46) and torque (40). Do not run it
  while `johnny-agent` owns the port.

## 6. Joints and calibration **[built]**

`robot_config.json` uses Studio's schema; unknown keys are ignored. The core adds an optional `"disabled": true`
per joint, and `--disable ID` does the same from the command line.
`q_mjcf = sign · (ticks − zero_ticks) · 2π/4096`. After EEPROM calibration in the square pose, the servo reads
2048 there, so `zero_ticks = 2048 − sign · square_deg · 4096/360`. `Joint::calibrated()` checks exactly that.
The loader warns about joints that are missing or uncalibrated, and refuses duplicate IDs and bad signs.
**The repo's test copy is Studio's placeholder** (IDs 1–18 in order, sign +1, zero 2048). The real map and
calibration live on the Pi (`~/johnny-agent/robot_config.json`, set 2026-12-20). Ask Praneeth before copying it.
Servo ID 12 is faulty: disable it or replace it.

## 7. IMU, StateEstimator and JohnnyState **[built]**

- `Imu`: reads the ICM-45686 data registers at 400 Hz (accel ±8 g, gyro ±2000 dps; FIFO later), rotates from
  `imu.mount_rpy_deg` into base_link, subtracts the gyro bias (2 s still at boot), and runs Mahony (kp 1,
  ki 0.02; accel used only while | |a|/g − 1 | < 0.15).
  - Outputs: `gravity_b = −R[2,:]` ((0,0,−1) upright), `gyro_b`, and `yaw = atan2` of R·fwd_b, with
    fwd_b = (0,−1,0) from the export.
  - **[HW?]** Check the mount: standing gravity_b must match `frames.gravity_obs_nominal` within a few degrees.
  - **[HW?]** Confirm the ODR code (Studio uses 0x08).
- `JohnnyState` (plain data):
  - per-joint q, dq (finite difference, no low-pass, as agreed with johnny-rl), target, load, temp, status,
    online, torque
  - ImuState (+ `imu_fresh` = age < 5 ms), BatteryStatus, safety flags, tilt
  - Posture {Unknown, Standing, Walking, Squatting, OneLeg, Sitting, LyingFaceUp, LyingFaceDown, Fallen, Falling, LyingSide},
    Motion, Health, a faulty-joint mask, a hot-joint mask, the active skill
  - t, t_obs, t_write and the per-phase µs
- Posture v1 (`StateEstimator::classify`), **tuned and tested on johnny-rl's labelled `posture.csv`**
  (`tests/test_posture.cpp`: 10,367 samples, **99.67 % overall**):
  - Fallen comes from the latched safety detector.
  - **Falling:** tilt > 25° and |gyro| > 0.3 rad/s (no debounce).
  - **Lying:** tilt > 55°; which body axis points down gives LyingFaceUp / LyingFaceDown (forward axis) or
    LyingSide (lateral axis).
  - The upright family needs tilt < 30°:
    - Sitting: both hip pitches < −1.2 (sim −1.74)
    - OneLeg: knee difference > 0.8 (walking ≤ 0.59, one-leg ≥ 0.98)
    - Squatting: mean knee > 0.40 (squat ≥ 0.46, walking ≤ 0.34)
    - otherwise Walking or Standing by motion
  - **Motion:** mean leg |dq| on above 0.35, off below 0.245 (grid-searched).
  - Per class: every class 100 % except Standing 98.0 % (34 settling samples read as walking).
  - On the robot a 0.2 s debounce is applied on top (Falling and Fallen are immediate).
  - Edge-triggered alerts: FellDown, StoodUp, Sitting, Walking, Stopped, ServoFault, ServoRecovered,
    ServoOverheat, ImuFault, ImuRecovered.
- **FK + foot contact [built]** (`src/kinematics`):
  - FK golden: 200 poses, body poses 5e-15, COM 7e-16, 0.5 µs per pose.
  - Geometric foot contact vs sim truth: OneLeg / Squat 100 %, Standing 99.0 %, Walking 98.4 %, with a 2 mm
    threshold (the swing foot lifts only ~2 cm).
  - Load sensing is not used yet. johnny-rl's other findings:
  OneLeg needs over 1 s of single support; Sitting has COM ≈ 0.06 m.
- v2: base velocity and odometry (leg kinematics + IMU, a small KF), COM over the support polygon.

## 8. Policy runtime **[built]**

`policy::PolicyExport::load(dir)` reads `policy.json` (format `johnny-policy/1`) and `weights.bin` (float32 LE,
row-major [out,in]). It checks the MJCF joint order and the obs-layout coverage. `PolicyRuntime::step()` runs:

```
obs (layout blocks: gravity_base, gyro×0.25, command×[4,4,1], joint_pos−q_default, joint_vel×0.05, prev_action,
     clock [sin,cos](2π·phase) or 0 when standing, heading_err = clip(wrap(yaw − ref_yaw), ±1), skill[4])
→ (obs − mean)/sqrt(var+eps), clip ±10 → MLP 66/64→256→256→128→18, ELU → a = clip(mean, ±1)
→ a_f = 0.6·a + 0.4·a_f → desired = q_default + ref_offsets + action_scale·a_f
→ rate limit vs the previous target (4 rad/s · dt) → clip(ctrl_lo, ctrl_hi)
→ phase = standing ? 0 : (phase + dt/T) mod 1;  ref_yaw = wrap(ref_yaw + cmd_yaw·dt);  prev_action = a (RAW)
```
Conventions checked against the golden data:
- obs k uses cmd k, phase k (clock zeroed when standing k) and prev_action = a from step k−1.
- Squat/oneleg skill obs use the skill state *before* the start-of-step advance.
- Commands apply between steps (squat: depth_from = depth_ref, move_t = 0).
- Reset: a_f = 0, prev_action = 0, q_target_prev = q_default, phase = 0, ref_yaw = current yaw.
- Standing = |vx| < 0.03, |vy| < 0.03 and |yaw| < 0.1.
- run_e1b only walks fast: never command it to stand or go backward.

**Golden results** (`tests/test_policy.cpp`, tolerance 1e-5, worst over all rows):

| export | rows | obs_norm | action_mean | a_f | ref_offsets | q_target | closed-loop q_target |
|---|---|---|---|---|---|---|---|
| omni_e1t | 700 | 2.3e-7 | 1.1e-6 | 4.3e-7 | 3e-16 | 2.6e-7 | 2.8e-7 |
| run_e1b | 500 | 1.8e-7 | 9.5e-7 | 4.6e-7 | 2e-15 | 2.0e-7 | 2.3e-7 |
| squat_e1 | 700 | 2.3e-7 | 4.8e-7 | 2.9e-7 | 3e-15 | 2.3e-7 | 3.0e-7 |
| oneleg_e1 | 850 | 2.3e-7 | 7.2e-7 | 3.2e-7 | 3e-15 | 1.7e-7 | 1.6e-7 |

"Closed-loop" means the runtime carries its own state across the whole episode, and only the sensor blocks come
from the golden file. A step takes ≈ 40 µs on the Mac; the Pi number is a TODO.

## 9. Skills and SkillManager **[built]** (`src/skills`, `config/skills.json`)

```cpp
class Skill {                                       // src/skills/skill.h
  virtual std::string_view name() const = 0;
  virtual ResourceSet resources() const = 0;        // RightArm | LeftArm | LeftLeg | RightLeg (MJCF 0-2 | 3-5 | 6-11 | 12-17)
  virtual Preconditions preconditions() const;      // posture set, battery not critical/low, IMU ok, no fault in the
                                                    // resources, max tilt, fall_detection on/off
  virtual Readiness canRun(const JohnnyState&) const;  // ok, or up to 4 reasons ("battery critical (10.10 V)")
  virtual bool set_params(const SkillParams&);      // true = clamped to the trained range
  virtual void enter(SkillContext&, const JohnnyState&) = 0;
  virtual void step(const JohnnyState&, JointTargets&, JointMask& drive) = 0;
  virtual bool done() const; virtual bool failed() const; virtual void exit(SkillContext&);
  virtual Interruptible interruptible() const;      // Anytime | SafeMoment (request_exit + can_exit_now) | Never
  virtual bool learned() const;                     // RL: self-collision alert-only
  virtual std::optional<Posture> result_posture() const;  // transition skills (edges of the graph)
  virtual bool limits(JointTargets& lo, JointTargets& hi) const;  // safety clamp override (policy ctrl range)
};
```
**The skills:**
- `PolicySkill(export)` and the named subclasses, with trained command ranges (clamped, and the clamp is reported):

  | skill | export | command range |
  |---|---|---|
  | `WalkSkill` | omni_e1t | vx −0.15…0.2, vy ±0.08, yaw ±0.6 |
  | `RunSkill` | run_e1b | vx **0.2**…0.35, yaw ±0.15. Never below 0.2, never commanded to stop |
  | `SquatSkill` | **squat_e1c** | depth 0…1 |
  | `OneLegSkill` | oneleg_e1 | side −1/0/+1 |

  Phases:
  - **Blend:** min-jerk 1.5 s from the measured pose to `q_default + ref_offsets(standing)`. It is scripted, so
    self-collision can block it.
  - **Settle:** tilt < 5° for 0.2 s (fail after 2 s).
  - `reset(yaw)`, then **Run**: learned; the safety clamp = the export's ctrl range, and the safety rate limit =
    its `max_ctrl_speed`.
  - **Stopping** on `request_exit()`: neutral command, then `can_exit_now()` once at rest for **1.0 s**
    (walk: standing and phase 0).
- **Walk ⇄ Run hand-over** (johnny-rl sim test, 30 trials each way; this is the only variant with 0/30 falls both
  ways. The hot hand-over I first planned fell 3/30 and 18/30.):
  1. The outgoing policy ramps its command to vx 0.2 (0.2 m/s²) and holds it for 1.5 s.
  2. Switch: incoming `reset(yaw)`, a_f = 0, prev_action = 0, q_target_prev = the current target, and
     **phase = the outgoing phase** (cycle fraction).
  3. The incoming policy holds 0.2 for 1 s, then ramps to its command.

  Run starts only from a running walk: `run` from standing plans walk → run. Stopping from run plans run → walk
  (hand-over) → stand.
- `GetUpSkill(getup3_e1)`: a keyframe reference plus a residual policy (obs 80 = base 60 + `q_ref(t) − q_default`,
  progress, face_up). Golden PASS: stages ≤ 6.3e-7; closed loop 1.7e-7 over 4 episodes.
  - Keys = [q0] + (rollover if face up) + prone; target = `q_ref(t+dt) + action_scale·a_f`.
  - Face down if gravity_b·axis_f > 0.5.
  - Fall detection off; **safety rate limit 40 rad/s** while it runs (per-skill `rate_limit_rad_s()`); Never
    interruptible.
  - Done when upright (and COM height > 0.85·h0 with FK) for 0.5 s after the script.
  - Retry: not standing 1 s after the script and the COM is low → restart from the current pose with the face
    re-detected (max 2), else failed → Hold. The retry path is tested on the mock; the golden doesn't cover it.
- `KeyframeSkill` (JSON, listed in `skills.json`; `@exports/...` = inside JOHNNY_RL_EXPORTS), e.g. johnny-rl's
  `keyframes/sit.json`:
  - 5 keys, 5.26 s; Standing → Sitting; fall detection off; Never interruptible.
  - Sim: sits 10/10, COM 0.059 m.
  - It needs ≥ 20 cm free behind Johnny, and has a 0.4 mm elbow–torso touch, so expect 1 SelfCollision alert.
  ```json
  {"name": "wave", "postures": ["Standing"], "result_posture": "Sitting", "fall_detection": true,
   "interruptible": "anytime|safe_moment|never",
   "keyframes": [{"t": 0.4, "q": {"right-arm-pitch": -1.0}}, {"t": 0.8, "q": {"right-arm-elbow": 0.8}}]}
  ```
  - Min-jerk **from the current target** to frame 1, then between frames; values carry forward.
  - Only the joints that are listed are driven.
  - With `result_posture` it is a transition skill (an edge in the graph).
- Basic skills:
  - `HoldSkill`: hold the measured pose. It takes over the resources of any skill that finishes or fails.
  - `RelaxSkill`: torque off.
  - `SafeSitSkill`: min-jerk 2.5 s **from the current target** into the squat_e1c depth-1 crouch, with fall
    detection off. Sim: 0/40 falls from a standing pose, and it holds ±0.2 BW pushes.
  - `EStopSkill`: latches the safety e-stop.

**SkillManager** (it is the loop's `TargetSource`). `Command::Skill` / `SkillStop` / `Velocity` on the RT queue
switch the loop to it.
- `request(name, params)` → **Accepted** (with the planned chain), **Rejected**(reasons) or **Queued**. Every
  result is also published as a `Log` alert.
- **Parallel** only with disjoint resources: wave (RightArm) + lean (Legs) run together. Policies claim all
  limbs. A Never-interruptible skill makes conflicting requests wait in a queue; free limbs still run.
- **Sequential:** conflicting active skills get `request_exit()`, and the next skill starts once they report
  `can_exit_now()`. For example, Walk stops and stands still before Squat blends in.
- **Transition graph:** a BFS over postures whose edges are the registered transition skills; it finds the
  shortest chain, or rejects. Tested: Sitting → `stand_up` → walk; LyingFaceDown → `getup` → `stand_up` → walk;
  no `stand_up` → "no transition from sitting".
  - Walking counts as Standing for planning.
  - Requests made while the posture is still Unknown (at startup) are queued until it is classified.
  - Non-posture reasons (battery, faults) of both the first chain step and the target are checked up front.
- **Alerts** (the dispatcher sets atomic flags; the RT tick reacts):
  - FellDown → abort everything, Relax, and log "getup available".
  - CriticalBattery while a policy runs → **stop first** (walk: v = 0 and standing for 1 s; run: hand over to
    walk first), then SafeSit from the target. Sim: a crouch started mid-stride falls 7–8/10, after stopping 0/30.
  - ServoFault on a **leg** joint while on the legs (the policy can't be trusted) → SafeSit at once, accepting the
    risk. Arm faults don't stop locomotion.
  - Publishes `SkillChanged`.
- **Velocity stream:** clamped, and it decays to 0 after 0.5 s without a refresh.
- **Per-source safety:** the loop polls `limits()` (on version change) and `fall_detection()` every tick.
  - The policy ctrl range is applied only while a policy runs; otherwise the robot_config limits apply.
  - Fall detection is the AND of the configured flag and every active skill's flag.
- Tests: `tests/test_skills.cpp`, 9 tests. They cover resources, keyframes, and planning (Sitting → stand_up → walk;
  Lying → getup → walk / squat) and rejection; parallelism and the queue; the walk blend → run → clamp → velocity
  decay → stop → squat in the loop; the walk → run → walk hand-over with the phase carried; the battery and fall
  reactions; the leg vs arm fault reaction; and get-up face down with its 40 rad/s limit, the queue behind it and
  a retry.
- Still to do: StandFromSit (in sim: lie back → roll → getup face-up chain), Scoot (johnny-rl has a different
  format) and Dock keyframes; Goal-level progress for the GoalManager.

## 10. Safety and self-collision **[built]**

The safety checks are separate leaves under `safety/` (above), in the sim's order: rate limit against the previous
target, then clamp.
- **Rate limit:** 4 rad/s, a no-op for policy output.
- **Clamp:** to the config limits, or to the policy's ctrl range via `set_limits()`.
- **Fall:** tilt > 50° for 60 ms → latch, freeze targets, torque off after 0.3 s; latched until `ClearFaults`.
  Per skill it can be switched off (`SafetyConfig::fall_detection`).
- **Battery:** warn < 10.8 V and critical < 10.2 V (flags for the SkillManager); cutoff < 9.6 V → torque off,
  latched. All held for 1 s.
- **IMU stale** (> 50 ms) → hold targets. **E-stop** → torque off on the next tick, latched.
- **While latched:** torque-off is re-sent every 25 ticks (SYNC_WRITE has no reply), and the source drops to Monitor.

**Self-collision: exact MuJoCo meshes, no capsules** (johnny-rl found that capsules either missed real
contacts or flagged normal poses: the arms hang millimetres from the hip brackets).
- `SelfCollisionChecker` (`src/collision/`, built when `JOHNNY_MUJOCO` finds the MuJoCo C library) loads
  `johnny_collision.xml` once (floor removed, 1040 excluded body pairs).
  - Per check: qpos = qpos0, the 18 joints set by name, `mj_kinematics` + `mj_collision`, never `mj_step`.
    So it is stateless and cannot drift.
  - Contacts are reported per **link pair** (link of a body = nearest ancestor with a joint), keeping the
    deepest contact.
- Stage `safety/self_collision` checks this tick's **target** pose (undriven joints use the measured q):
  - **Scripted sources** (keyframes, gestures, `set_joints`, `go_pose`): `mode_scripted: block`. The final targets
    are replaced by the last collision-free targets; this also becomes the rate-limit reference.
  - **Learned sources** (RL policies, `TargetSource::learned()`): `mode_policy: alert`. They are never blocked,
    because blocking mid-stride causes falls.
  - Either way: the `kFlagSelfCollision` flag, `JohnnyState.self_collision_{pairs,min_dist,ticks}`, and **one**
    `SelfCollision` alert per source entry (the pair names and depth); after that only the count grows.
  - Params: `mode_policy`, `mode_scripted`, `margin_m` (contacts shallower than the margin are tolerated).
- **Golden** (`tests/test_collision.cpp`), 4076 poses (2002 random + 2074 policy; 1541 with contacts):
  - **0 link-pair mismatches**
  - depth within 0.13 mm. The deepest-contact definition differs slightly; the tolerance is 0.5 mm.
  - 28 µs per check on the Mac (the stage costs 33 µs). The Pi 4B is guessed at 0.2–0.7 ms; if it is too slow,
    set `every_n_ticks: 2`.
  - A loop test drives a scripted and a learned source into a colliding pose: scripted is held collision-free,
    learned reaches it, and each raises exactly 1 alert.
- **Expect alerts only from squat_e1.** omni_e1t has 0 contacts in 5,025 standing/walking poses. squat_e1's
  standing phase touches an elbow to the hip-pitch bracket (≤ 6 mm), and the sit script touches by 0.4 mm.
  johnny-rl is retraining as squat_e1c (arms-vs-body contact penalty).
- **MuJoCo version:** the goldens were made with 3.15. The Mac build links the 3.14.0 wheel, which explains the
  0.13 mm depth difference. Use ≥ 3.15 on the Pi.
- **Relocatable model:** `~/PycharmProjects/johnny-rl/rl/exports/collision/bundle/` (johnny_collision.xml with
  `meshdir="./"` + meshes/, 71 STLs, 109 MB, 0 golden mismatches). Copy the folder to the Pi.
- **Pi:** link the official MuJoCo aarch64 Linux release (`-DMUJOCO_ROOT=/opt/mujoco-3.x`); run with
  `--collision-model <bundle>/johnny_collision.xml`.
- `UnexpectedContact` **[built v1, alert-only]** (`src/robot/contact_detector.*`, stage
  `estimation/unexpected_contact`), rules from johnny-rl's loads dataset (`rl/exports/loads`, replayed in
  `tests/test_contact.cpp`):
  - blocked arm: |target − q| > 0.07 rad AND |load| > 0.40 for 0.1 s, arm joints only, only when the active
    skills expect free arms (`GuardProfile::arm_contact`; off for policies, sit, scoot, getup). Sim: 3/3 blocked
    swings, 0 false alerts on the free swing. A weak signal (load 0.52 blocked vs 0.40 free): re-tune on the robot.
  - bump: tilt rate |gyro_xy| > 0.8 rad/s while still and upright. 0 false alerts standing / squat / one-leg; only the
    largest pushes are seen (the policy absorbs 0.15–0.2 BW).
  - leg odometry **[built]** (`src/kinematics/leg_odometry.*`, in the foot_contact stage): the **COM** velocity
    from each stance foot, v = −ṗ − ω × p with p = sole centroid − COM (the base_link origin is off-centre and circles
    while turning), averaged over the feet in contact, horizontal, outliers > 0.2 m/s from the filtered value rejected
    (at most 0.2 s in a row: the FK contact switch is ~2 ticks late at touchdown / lift-off), low-passed 0.4 s →
    `JohnnyState::odom_fwd / odom_lat / odom_x / odom_y` (also in `state_get`). loads.csv vs COM truth (heading frame):
    every walk / run / spin / side / arc scenario within 0.025 m/s forward and 0.02 lateral (fwd 0.15: 0.145 vs 0.157,
    back: −0.094 vs −0.094, spin: 0.013 vs 0.007, side: lat 0.029 vs 0.037, run 0.3: 0.294 vs 0.317). With truth
    contact the error is ~0.002 m/s.
  - not detectable from load / IMU: walking into a wall (feet and knees touch first, like stepping; the sim fell
    within 1 s every time). Leg odometry does not see it either: the forward speed stays ~0.12–0.18 m/s in the 0.5 s
    after first contact (the feet keep stepping until the fall). Needs a range sensor; the planner moves in short
    steps meanwhile.

### Servo guards **[built]** (`src/control/servo_guard.*`, stages `safety/servo_temperature_guard`, `servo_overload_guard`)
Run after battery_cutoff and before rate_limit / joint_limits, so the result is still rate-limited and clamped.
- **Temperature** (temp_c from the slow round-robin read): ≥ `limit_c` 62 °C → `kFlagServoHot` + `ServoOverheat`
  (Critical) once per joint, re-armed below limit − `hyst_c` 5. For a **leg** joint the SkillManager reacts like a
  critical battery: a running policy stops first, then safe_sit. ≥ `shutdown_c` 67 °C → **arm** joints go limp
  (target = measured q). Legs are never limped by us (that collapses the robot); the STS3215's own 70 °C protection is
  the last line.
- **Overload** (|load| = fraction of max torque): ≥ `overload_frac` 0.9 for the profile's duration (default
  `overload_s` 1 s) → `kFlagServoOverload` + `ServoOverload` (Warning) once per joint, re-armed below `clear_frac` 0.6
  and at most every `alert_cooldown_s` 10 s. The action comes from the active skill's **GuardProfile**
  (`Skill::guard_profile()`, overridable in config/skills.json `"guards"`):
  - `ease` (default for scripted skills: holds, gestures): the target is held within `backoff_rad` 0.05 of the
    measured position (bounds the stall torque)
  - `alert` (default for policies; sit / scoot / getup / oneleg / safe_sit with `overload_s` 5): alert only. The
    dataset shows these saturate on purpose: oneleg stance hip 4.2 s, getup hips 1.4–1.6 s, sit arms 1.0 s.
  - `off`: relax, estop
  - The SkillManager combines them: overload from the main skill; arms checked for contact only if every arm-owning
    skill has `arm_contact`.
- All thresholds are guesses until there is real servo data: tune them in config/rt_loop.json.
- Mock: a servo limited by its goal-speed profile reports 25 % load (a real STS reports PWM duty), so slow scripted
  moves don't read as stalls; `MockServo::external_load` simulates a real stall.

## 10b. Planner interface: GoalManager **[built: v1]**

A high-level planner (a local LLM on the Mac Studio) decides *what* Johnny does: walk, sit, turn, go somewhere,
dock. It submits **Goals** into a queue. A `GoalManager` sits in front of the SkillManager and turns goals into
skill requests and commands. The planner **never** produces joint targets or bus/register commands.

```
planner (LLM)  ── WS :8766 (JSON) ──┐
ROS 2 action /johnny/execute_goal ──┼─► GoalManager ──► SkillManager ──► skill_step (RT) ──► safety ──► bus
Studio :8765 (operator) ────────────┘   queue, authority, guards,          canRun / transitions
/cmd_vel (Twist) → velocity goal        lifecycle events → AlertBus / sinks
```

**Goal** (`"goal_submit"` message, or the ROS 2 action goal):
```jsonc
{ "id": "g-0042",                 // client-chosen, unique per source (the server prefixes the source)
  "type": "skill",                // skill | velocity | move_relative | wait | gesture | say* | led*  (* later)
  "params": { ... },              // per type, below
  "priority": 0,                  // within one source; a higher number runs first
  "source": "planner",            // set by the front end, not trusted from the client: estop > operator > planner > idle
  "timeout_s": 20,                // mandatory for velocity / move_relative; default per type otherwise
  "preempt": "queue",             // what to do if something is active: queue | preempt_lower | reject_if_busy
  "after": "g-0041" }             // optional: start only after that goal Succeeded (Failed → this one Cancelled)
```
Parameters per type (ranges are clamped to the active skill's **trained** command ranges, and the clamp is reported):
```jsonc
{ "type": "skill", "params": { "skill": "stand" } }        // stand | sit | walk | run | squat | oneleg | getup | scoot | dock | relax
{ "type": "skill", "params": { "skill": "squat", "depth": 0.6 } }           // 0..1
{ "type": "skill", "params": { "skill": "oneleg", "side": "left" } }        // left | right
{ "type": "velocity", "params": { "vx": 0.15, "vy": 0.0, "yaw": 0.0, "duration_s": 3.0 } }
                                  // omni_e1t: vx -0.15..0.2, vy ±0.08, yaw ±0.6 rad/s; then stop and stand
{ "type": "move_relative", "params": { "dx": 0.5, "dy": 0.0, "dyaw": 1.57 } }
                                  // m, m, rad. v1: closed loop on yaw (IMU), dx/dy by time-at-speed;
                                  // closed loop on odometry once StateEstimator v2 has it
{ "type": "wait", "params": { "duration_s": 2.0 } }
{ "type": "gesture", "params": { "name": "wave" } }                         // a KeyframeSkill (self-collision blocks)
```
**Lifecycle**:
- `Queued → Accepted | Rejected(reasons) → Active → Succeeded | Failed(reason) | Cancelled | Preempted`
- Every transition is sent as a `goal_status` event, and Rejected/Failed carry the `canRun` reasons:
```jsonc
{ "type": "goal_status", "id": "planner:g-0042", "status": "rejected",
  "reasons": ["battery critical (10.1 V)", "servo 12 offline"], "t": 1234.567 }
{ "type": "goal_status", "id": "planner:g-0043", "status": "active", "skill": "walk",
  "progress": 0.4, "clamped": { "vx": [0.3, 0.2] } }
{ "type": "goal_status", "id": "planner:g-0043", "status": "failed", "reason": "FellDown during walk" }
{ "type": "goal_status", "id": "planner:g-0044", "status": "preempted", "by": "operator:stop" }
```
**Operations**:
- `goal_submit`, `goal_cancel {id}`, `goal_clear`, `goal_list`, `goal_status {id}` → reply `{queue: [...], active: {...}}`.
- Goals run one after another by default; `after` adds a dependency.

**Authority**, highest first: Safety / E-stop > Studio operator > planner > idle behaviours.
- A higher source preempts a lower one.
- While the operator is driving, planner goals are queued or rejected, as set by the `operator_override` config.

**Guards:**
- goals only, never joints or registers
- params clamped to the trained ranges
- a mandatory timeout on motion goals
- a submission rate limit (default 5 per s)
- a queue cap (default 16)
- a **planner heartbeat**: if no `ping` for `heartbeat_s` (2 s) while a planner goal is active → cancel it, stop
  and stand
- the skill layer's `canRun` and the RT safety layer stay in force underneath, unchanged

**Transports:**
- **Planner WebSocket :8766.** The same JSON style as Studio. The client sends `{"type":"hello","role":"planner"}`,
  then gets the `goal_*` ops plus the `state` (a JohnnyState summary at 10 Hz), `alert` and `goal_status` streams.
  This is the easy path for an LLM on macOS: no DDS needed over Wi-Fi.
- **ROS 2** (`johnny_ros2`):
  - action `/johnny/execute_goal` (`johnny_msgs/action/ExecuteGoal`: goal = type + params JSON; feedback =
    status/progress; result = status + reason)
  - `/cmd_vel` Twist → a velocity goal with a 0.5 s timeout
  - topics `/johnny/state`, `/johnny/alerts`, `/johnny/goal_status`
  - later for Nav2: `/odom` and tf odom→base_link
- **Studio :8765** stays the operator channel. Its `skill` / `velocity` / `stop` messages become goals with
  source operator.

**Config:**
```jsonc
"planner": { "enabled": true, "port": 8766,
             "allowed_types": ["skill","velocity","move_relative","wait","gesture"],
             "max": { "vx": 0.2, "vy": 0.08, "yaw": 0.6 }, "heartbeat_s": 2.0,
             "operator_override": "queue", "max_queue": 16, "max_submit_per_s": 5 }
```
An LLM tool/function spec can be generated directly from the type table above: one function per goal type plus
cancel and status.

### 10b.x As built (v1, 2026-12-22)
- Code: `src/goals/goal_manager.*` (queue, lifecycle, guards), `src/goals/planner_server.*` (:8766), `src/net/ws_server.*`
  (dependency-free RFC 6455 server + test client). Start: `johnny-core --skills config/skills.json --planner 8766`.
- Wire messages (port 8766 = Planner source only):
  - in: `hello{role:"planner"}`, `ping{t}` (any message = heartbeat; 2 s timeout cancels the active planner goal and
    stands), `goal_submit{goal}`, `goal_cancel{id}`, `goal_clear`, `goal_list`, `goal_get{id}`, `state_get`, `loop_stats`
  - out: `hello_ack{skills}`, `pong{t}`, `goal_status{id,status,reasons?,reason?,clamped?,skill?,by?,progress?,t}`
    (broadcast), `goal_list{queue,active}`, `goal{id,status}`, `goal_cleared{n}`,
    `state{posture,battery_v,battery_low,battery_critical,faulty_joints,safety_flags,skill}`,
    `loop_stats{tick{mean_us,p99_us,max_us,period_us,ticks,overruns}, nodes[{path,depth,group,enabled,...}]}`, `error{error}`
- Auth: `--planner-token SECRET` (or env `JOHNNY_PLANNER_TOKEN`): a client must send `hello{role:"planner", token}`
  first; until then only `hello` / `ping` are answered (and pings don't count as heartbeat). Without a token the
  app warns at start unless bound to 127.0.0.1.
- Ids are namespaced `planner:<client id>`. `stand` = walk at zero velocity. `{skill:"scoot", direction:"back"|"forward"}`
  aliases scoot_back / scoot_fwd.
- Completion: policy skills succeed when the policy reaches Run; transition skills (with a result posture: sit, getup,
  scoot) when they finish (failed with the skill's reason otherwise); velocity after duration_s; move_relative =
  timed translation then a closed-loop turn on IMU yaw (tol 0.05 rad).
- Correlation: `Command::req_id` ↔ `SkillStatus::last_req_id` (seqlock snapshot published by the SkillManager at 25 Hz,
  no allocation per tick).
- Integration test: johnny-rl `rl/exports/planner/planner_bridge.py --demo` against `--mock` (the mock IMU turns at
  the commanded yaw rate): stand → walk 2 s → turn 90° → sit, all succeeded.

## 11. AlertBus **[built]**

`Alert` is fixed-size plain data: type, severity Info/Warning/Critical, t, source[24], joint, servo_id, value,
text[64]. Types:
- battery: LowBattery, CriticalBattery, BatteryCutoff, BatteryOk, Charging, ChargingStopped
- posture and motion: FellDown, StoodUp, Walking, Stopped, Sitting
- servos and IMU: ServoFault, ServoRecovered, ServoOverheat, ImuFault, ImuRecovered
- bus: BusLost, BusRecovered
- loop and control: Overrun, OverrunRisk, SelfCollision, EStop, TorqueOff, SkillChanged
- Log

The SelfCollision and UnexpectedContact types will be added with those stages.

How it works:
- `publish()` is lock-free and safe from the RT thread.
- The dispatcher thread calls subscribers, so a slow subscriber never stalls the loop.
- `subscribe(type | filter | severity | all, cb)` returns an RAII `Subscription`; unsubscribing from inside a
  callback is safe.
- Producers are edge-triggered (`EdgeTrigger`).

Who raises what:
- BatteryManager → battery alerts
- StateEstimator → posture, servo and IMU alerts
- ControlLoop → EStop, TorqueOff, Overrun, OverrunRisk, BusLost, SkillChanged
- [planned] SkillManager → skill and posture transitions

The safety-critical reactions happen in the RT safety layer within one tick. Alerts are the notification path only.

## 12. Battery **[built]**

`BatteryManager` (3S1P 21700):
- level %: OCV curve per cell with IR-drop compensation (`V + I·0.12 Ω`, tunable), smoothed with τ 5 s
- `isDischarging()` / `isCharging()`: from the current sign, with a ±50 mA dead band (+ = discharging)
- `isLowBattery()`: < 10.8 V, clears above 11.0 V
- `isCriticallyLowBattery()`: < 10.2 V, clears above 10.5 V
- every threshold is held for 1 s

## 13. Studio protocol, telemetry and ROS 2

- **Studio protocol [built: M4 phase 1, 2026-12-22; Praneeth approved replacing the Pi agent]**
  (`src/net/studio_server.{h,cpp}`, `johnny-core --studio 8765`). johnny-core speaks johnny-agent's protocol on
  WS :8765, so one process owns the servo bus, IMU and INA226, and Studio keeps working while Johnny walks.
  - **Wire format:** exactly the agent's. `{"cmd", "rid", ...}` → `{"type": "reply", "rid", "ok", "result" | "error"}`.
    `hello` on connect (also sent in answer to `{"cmd":"hello"}`), and `telemetry` at 20 Hz (`--studio-hz`).
    Every message starts with `{"type": "<t>"`, like Python's `json.dumps`, because Studio's recorder and UART
    framing test that prefix. `hello.agent` is `"johnny-agent"`, which Studio's discovery requires;
    `impl: "johnny-core"` and `version: 2` are added.
  - **Telemetry:** the agent's shape: `servos[]` (id, joint, ok, ticks, q, speed, load %, voltage, temp, status,
    moving, current_ma, torque, goal_ticks, q_goal), `power` (bus_v, current_a, power_w, shunt_mv, energy_wh),
    `imu` (quat, rpy_deg, gyro, accel), `gesture`, `bus_errors`, `system`.
    It adds `core` (source, posture, motion, health, tilt, safety flags, battery %, faults, self-collision,
    `studio_blocked` reason, loop timing and overruns, odometry, skill status). Servo values come from
    `JohnnyState`, which now also carries raw/goal ticks, servo V/A, the moving flags and the bus error count.
    The server thread reads the seqlock and never touches the bus.
  - **Threads:** the WS thread answers fast commands at once. A worker thread runs the bus/config tools and the
    `skill` wait. A gesture thread posts targets at 50 Hz.
  - **Motion → `Command::Operator{Joints,Torque,Hold}` → `OperatorSource`** (scripted). These are `set_joints`,
    `set_position` (joint ids), `go_pose`, `play_gesture` and `torque`.
    - They go through every safety stage: rate limit 4 rad/s, joint limits, and the self-collision block.
    - The source holds the joints that have torque on at their measured pose. A joint that is turned on gets
      goal = present first, then torque on, so it never jumps to an old goal.
    - Fall detection is off for this source (bench work; the agent had none).
    - `speed`/`acc` of set_position are ignored: the loop writes acc = speed = 0.
  - **Bus tools → service window:** `read_reg`, `write_reg`, `read_all_regs`, `scan`, `wiggle`, `set_zero`,
    `update_joint`, and raw-tick `set_position` for ids not in the config.
    - `ControlLoop::acquire_bus()` pauses the loop between ticks. No stage runs and nothing is published; the
      servos hold their own goal. The worker then owns the StsBus and may change joint configs.
    - `release_bus(flags)` reloads the safety base limits after a recalibration, and re-syncs the operator pose
      (or resets acc/speed in monitor) after moves.
    - A posted EStop aborts a running scan or wiggle (`service_abort()`).
    - Scan restores the bus stats afterwards, so missing IDs are not counted as errors.
  - **Authority:** `TargetSource::operator_may_take_over()`. SkillManager says yes only when idle, holding or
    relaxed, with no plan or queue pending.
    - While a skill runs, Studio motion, bus tools and gestures are **refused with the reason**. This is checked
      twice: by the server, which gives the reason in the reply, and in the RT `handle()`.
    - `stop` → `SkillStop` while a skill runs (walk: stop and stand), otherwise `OperatorHold` (hold where we are).
    - `torque off` always wins. For all joints, or while a skill runs, it means `TorqueOff` → Monitor.
    - An e-stop (`estop`) or a latched torque-off refuses motion until `clear_faults`.
  - **Calibration (`set_zero`, `update_joint`):** these keep the agent's square-pose and remap semantics.
    - Studio's smoke test needs a pure zero change to shift limits and startup/rest to the same physical spot.
    - Not copied from the agent: **a sign flip keeps min/max** (they are MJCF angles), where the agent mirrored them.
    - The file is written through a .tmp file and a rename, after one `robot_config.json.bak-<time>` copy per
      session. With `--mock` and no `--config`, edits stay in memory.
    - id/bus changes are saved and replied with `restart_required`.
  - **v2 commands:** `skill {name, vx, vy, yaw, depth, side}` (waits for the SkillManager verdict and replies
    accepted/queued, or an error with the reasons), `skill_stop`, `velocity`, `estop`, `clear_faults`,
    `zero_heading` (a Studio display offset only), `loop_stats`, `skill_status`, `list_skills`.
  - **Events:** `gesture_started/done/stopped` (plus `reason`), `overtemp` (from the ServoOverheat alert), `power`,
    and every alert as `{"type": "event", "event": "alert", "alert": {type, severity, source, text, joint, ...}}`.
  - **Not yet (phase 2):** the dock UART transport (/dev/serial0, 921600, newline JSON: same `handle()`), and
    the Bluetooth Wi-Fi setup (stays in johnny-agent/ble_setup.py, which needs no bus).
  - **Port clash:** Studio's built-in mock agent uses :8766, the planner's default. The proposed fix is on
    Studio's side (`MOCK_PORT = 8767`), because johnny-rl's planner_bridge already uses 8766.
- **TelemetryManager [built]:** the RT thread pushes every JohnnyState into a lock-free queue. The telemetry
  thread hands states and alerts to the sinks: `ConsoleSink`, and `CsvLogSink` (one row per tick with t,
  obs→write µs, phase timings, posture, IMU, battery, q, dq and targets, plus `.alerts.csv`).
- **ROS 2 [planned]:** an optional colcon package `johnny_ros2` (target ROS 2 Jazzy, Ubuntu 24.04 on the Pi 4B,
  or a Pi OS build from source; to be confirmed) behind `JOHNNY_ROS2`. The core library stays ROS-free.
  - Publishes `sensor_msgs/JointState` (MJCF names), `sensor_msgs/Imu`, `sensor_msgs/BatteryState`, and
    `johnny_msgs/Alert` on `/johnny/alerts`.
  - Subscribes `/cmd_vel` (`geometry_msgs/Twist` → velocity).
  - Services for the skills (stand, sit, getup, estop); tf2 base_link and robot_state_publisher are optional.
  - The node reads TelemetryManager/StateEstimator snapshots and posts into the same command queue as Studio.
    It never runs the loop.

## 14. Build, test and run

```bash
cmake -S . -B build && cmake --build build -j8      # fetches nlohmann_json 3.11.3 + GoogleTest 1.15.2
./build/johnny-tests                                # 73 tests: protocol, bus (mock), joints, sensors, safety,
                                                    # alerts, battery, robot/control loop, stage tree, policy
                                                    # golden, MuJoCo collision golden + collision stage
./build/johnny-core --mock --hold --seconds 5 --rt-config config/rt_loop.json --log /tmp/run.csv \
    --collision-model ~/PycharmProjects/johnny-rl/rl/exports/collision/johnny_collision.xml
./build/johnny-bus-bench --mock --ids 1-18 --exclude 12 --slow
# on the Pi (stop johnny-agent first: sudo systemctl stop johnny-agent)
./build/johnny-bus-bench --port /dev/ttyACM0 --ids 1-18 --exclude 12 --cycles 1000 --slow
./build/johnny-core --config ~/johnny-agent/robot_config.json --rt-config config/rt_loop.json        # monitor only
```
CMake options: `-DJOHNNY_MUJOCO=OFF` builds without the collision checker; `-DMUJOCO_ROOT=...` points to the MuJoCo
release (on the Mac the default is johnny-rl's venv wheel; the build relinks a copy of its dylib inside `build/`).
The policy and collision golden tests read `JOHNNY_RL_EXPORTS` (default `~/PycharmProjects/johnny-rl/rl/exports`) and are
skipped if it is missing.

## 15. Next steps, in order

1. Posture classifier tuned and tested against `posture.csv`; FK from `kinematics.json` + golden FK test; foot contact.
2. Skill / SkillManager / PolicySkill (WalkSkill first) with the start-pose blend, then KeyframeSkill and the basics.
3. GoalManager + the planner WS :8766 (schema in §10b), with the Studio protocol server.
3b. Self-collision on the Pi: install the MuJoCo aarch64 release and measure the check time.
4. ~~A `sysid` tool~~ **[built]** `johnny-sysid` (apps/sysid.cpp, src/sysid/), format `johnny-sysid/2` for
   johnny-rl's `rl/fit_sysid.py`: per joint (`--joints right-arm-elbow,right-arm-pitch --config robot_config.json`,
   ≥ 2 joints with different inertia / gravity, one at a time) a 3 s static hold (limb horizontal: load → torque), steps
   ±0.1 / ±0.3 / ±0.6 rad (±0.6 saturates speed / torque), a 0.2→8 Hz 0.1 rad chirp, at 200 Hz. CSV per joint (goal,
   position, speed, load, voltage, temp, status, moving, current, `t_write_us / t_ack_us / t_read_us`) + `.json`
   (joint, servo id, the full 18-joint start pose in MJCF rad, registers 0-1, 7, 9-13, 21-23, 33, 40, 41, 46, 48,
   plan). Caps 0.65 / 0.15 rad / 12 Hz, angle-limit check, abort on status / 60 °C / load > 90 % for 0.5 s, torque
   state restored; the real bus needs `--confirm`. Mock: 200 Hz, write ack 0.31 ms, read 0.45 ms.
5. The Studio protocol in C++ (after Praneeth's OK), then the `johnny_ros2` package.
6. On the Pi: bus bench, loop jitter (stock vs PREEMPT_RT), policy step time, IMU mount check.

## 16. Open questions

**[HW?]**
- the real servo map and calibration (on the Pi)
- the ID 12 replacement
- the IMU mount rotation and ODR code
- whether goal speed 46 = 0 means unlimited
- FE-URT turnaround and the 18-servo read time on the real bus
- return_delay = 0
- kernel jitter
- the e-stop GPIO

**[Praneeth]**
- OK to replace `johnny_agent.py` with the C++ core speaking the same protocol?
- ROS 2 distro and OS on the Pi.
