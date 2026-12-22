# Johnny — policy registry for sim2real

One line per trained policy: what it does, the exact files to deploy, and how good it is in sim.
All paths are relative to `rl/`. Every run folder has `config.json` (env settings, needed to rebuild the
observation/action interface) and `train_args.json` (exact training command).

## How to deploy any policy here
A deployable policy = **3 things**: the PPO `.zip`, the matching **VecNormalize `.pkl`** (observation mean/var — the policy
is useless without it) and the run's `config.json` (gait period, reference-gait gains, arm pose; the reference gait
is part of the controller and must run on the robot too).

Control loop (50 Hz, `control_dt` 0.02 s):
1. obs (66) = [gravity in base frame (3), 0.25·gyro (3), command·[4,4,1] (3), joint pos − rest (18), 0.05·joint vel (18),
   previous action (18), gait clock sin/cos(2π·phase) (2, zeros when standing), clip(heading error, ±1) (1)]
2. normalise with the pkl: `(obs − mean) / sqrt(var + 1e-8)`, clip ±10
3. action = policy mean (deterministic), clip ±1; EMA filter `a_f = 0.6·a + 0.4·a_f`
4. joint target = rest pose + **reference gait offsets** (`WalkEnv._ref_offsets()`, clock-driven) + scale·a_f,
   rate-limited and clipped to the joint limits; phase += 0.02 / gait_period (phase frozen at 0 while standing)
5. "standing" = |vx|<0.03 and |vy|<0.03 and |yaw|<0.1 → clock zeroed, reference legs at rest (arms still down)

Sim assumptions to verify on the real servos: kp 17, joint damping 0.64 N·m·s/rad, armature 0.01, friction 0.05 N·m,
STS3215 torque–speed curve (3 N·m stall, 4.7 rad/s no-load), knee ≥ 0.

**MJCF joint-name gotcha (matters for wiring the real servos):** in descriptor2 `<side>-hip-yaw` rotates about the
*forward* axis (it is really hip roll / abduction) and `<side>-hip-roll` rotates about the *vertical* axis (really hip
yaw). The policies use the MJCF names; map them to the physical servo by **axis**, not by name.

## Current robot: johnny_e1.xml (2.06 kg, all electronics) — deploy THESE (17 Nov)
Older-model (descriptor2) policies further down are kept only as reference; they were trained on the old mass/COM.

| policy | skill | deploy files (zip / pkl / config) | sim result |
|---|---|---|---|
| **omni_e1t** ★ | ONE policy: walk fwd 0–0.2, backward to −0.15, turn in place ±0.6 rad/s, curves (radius ≥ 0.25 m), **sidestep ±0.08**, stand, **push recovery** | `runs/omni_e1t/final_model.zip` / `runs/omni_e1t/vecnormalize.pkl` / `runs/omni_e1t/config.json` | 0.157 m/s @0.15 (stride 12.4 cm, 2 cm clearance, 83 % single support); −0.10 @−0.12; ±0.61 rad/s; sidestep 0.045 m/s @0.08; 0/40 falls; **feet never touch** (min gap 1.5–14 mm by mode); pushes: standing 0.15 BW 20/20, walking 0.15 BW 18/20, front shove ≥ 0.2 BW fails |
| **run_e1b** ★ | fast walk 0.2–0.4 m/s | `runs/run_e1b/final_model.zip` / `runs/run_e1b/vecnormalize.pkl` / `runs/run_e1b/config.json` | 0.32 m/s @0.35, stride 19.8 cm, 3.2 steps/s, no flight phase; feet never touch (min gap 9 mm) |
| **squat_e1c** ★ (22 Dec, replaces squat_e1) | squat to commanded depth and stand up, **arms never touch the body** | `runs/squat_e1c/final_model.zip` / `runs/squat_e1c/vecnormalize.pkl` / `runs/squat_e1c/config.json` (C++ export: `exports/squat_e1c/`) | same quality as squat_e1 (knee 83° @1.0, tilt ≤ 1.6° with noise, 0 falls) and **0/6750 exact-mesh self-contact poses** (squat_e1: 36.9 %, elbow 6 mm into the hip bracket). Fine-tuned 6M with `--self-collision arms --arm-contact-w 1.0`; check: `eval_squat_collision.py` |
| squat_e1 (superseded) | squat to commanded depth and stand up | `runs/squat_e1/final_model.zip` / `runs/squat_e1/vecnormalize.pkl` / `runs/squat_e1/config.json` | full and half depth, 0 falls |
| **oneleg_e1** ★ | stand on either leg on command | `runs/oneleg_e1/final_model.zip` / `runs/oneleg_e1/vecnormalize.pkl` / `runs/oneleg_e1/config.json` | either leg 6 s, free foot 3.9 cm up, 0/3 falls with 0.1 BW pushes |
| **getup3_e1** ★ | get up from face-down / face-up (keyframe script + RL residual, retries) | `runs/getup3_e1/final_model.zip` / `runs/getup3_e1/vecnormalize.pkl` / `runs/getup3_e1/config.json` (+ `../stance/keyframes/kneel_to_stand_e1.json`, `../stance/keyframes/getup_script_rollover_e1.json`) | 40/40 nominal, 40/40 at ±20 % servo error, 38/40 at ±30 %; 4.9 s face-down, 7.6 s face-up |
| sit / sit→stand (scripts) | sit down with legs out; stand up via lie back → roll → get up | `../stance/keyframes/sit_script_sitc_e1.json` + the get-up keyframes, played by `../stance/lunge_script.py` | sit→stand 19/20 with retries; sensitive to mass (8/20 if printed parts weigh 45 % of CAD) |
| **scoot back / forward (scripts, docking)** | seated: bottom-walk BACKWARD (dock), heel-pull FORWARD (undock); ends in the sitc seated pose so sit→stand works after | `../stance/keyframes/scoot_back.json` (alternating gait, 12 params/frame, 2nd half mirrored), `../stance/keyframes/scoot_fwd.json` (symmetric); play with `../stance/scoot_script.py --dir back\|fwd --play ...` (start = sitc seated) | back 10–12 cm per 4 cycles (9.6 s, ~1.1 cm/s), fwd 15–21 cm per 4 cycles (6.4 s, ~3 cm/s); yaw ≤ 6°, lateral ≤ 2.5 cm, 8/8 seeds; sit→scoot→stand 3/3 (stands on retry 2). Friction 0.8 everywhere in sim — real PLA bottom vs rubber feet should help. Note: the sit alone moves the back 16–18 cm backward (±1 cm) — position the robot ~17 cm in front of the dock and sit |

Full history and numbers: `E1_NIGHT_REPORT.md`. Training chain: `launch_e1.py` (intermediate parents deleted in the 17 Nov cleanup; each run's `train_args.json` + `train.log` are kept).

## Older model (descriptor2) — reference only


| policy | skill | deploy files (zip / pkl / config) | sim result | notes |
|---|---|---|---|---|
| **walk_v7b @14M** ★ | forward walk 0–0.2 m/s, gentle turns, stand | `runs/walk_v7b/ckpt/ppo_13999944_steps.zip` / `runs/walk_v7b/ckpt/ppo_vecnormalize_13999944_steps.pkl` / `runs/walk_v7b/config.json` | 0.151 m/s @0.15, stride 12 cm, 2.4 steps/s, 85 % single support, arm swing, 180 J/m, 0 falls; also turns ±0.45 rad/s (in place and while walking) although trained on ±0.2; **cannot walk backward** | most human-like; calm standing (jitter 0.064) |

### Added 29 Oct (morning): backward, turning, spin, fast walk — all fine-tuned from walk_v7b @14M
Recommended picks: **all-in-one → `omni_v4`** (arms at the sides, efficient); **fast → `run_v2`**; **squat → `squat_v1`**.
Numbers from `motion_report.py` (2 × 10 s per command, deterministic, no noise, 0 falls in every row unless noted).
J/m = mechanical energy Σ|τ·q̇| per metre walked; J/rad per radian turned (spin).

| policy | skill | deploy files (zip / pkl / config) | forward | backward | spin in place | walking turn | energy | arms |
|---|---|---|---|---|---|---|---|---|
| **omni_v4** ★★ | ONE policy, best: omni_v3 + arms kept down while standing too | `runs/omni_v4/final_model.zip` / `runs/omni_v4/vecnormalize.pkl` / `runs/omni_v4/config.json` | 0.177 m/s @0.2, stride 14.2 cm | −0.148 @−0.15, stride 11.9 cm | +0.63 / −0.60 @±0.6 | 0.147 & 0.41 @(0.15, 0.4) | **117–122 J/m, 20 J/rad**, τ 0.57–0.78 N·m; standing 2 W | swing 0.6–0.7 rad walking, **1–3° out in every mode** |
| **run_v2** ★ | fast walk / power-walk 0.2–0.4 m/s (+ gentle turns) | `runs/run_v2/final_model.zip` / `runs/run_v2/vecnormalize.pkl` / `runs/run_v2/config.json` | **0.36 m/s @0.4, stride 21.6 cm, 3.3 steps/s**, 93 % single support | – | – | 0.294 & 0.18 @(0.3, 0.2) | 104–157 J/m, τ 1.1–1.2 N·m (37 W) | swing 0.6 rad |

Caveats for sim2real:
* **No real running** (flight phase) yet: run_v2's reference schedules 8 % flight but the policy keeps a foot down (0 % flight).
  At 3.3 steps/s the STS3215 speed limit (4.7 rad/s) and 0.6 rad arm swing are already at the edge.
* Arm swing saturates at ~0.6 rad peak-to-peak whatever the gain: a bigger swing at this cadence needs >4 rad/s of arm speed
  (target rate limit 4 rad/s, servo 4.7 rad/s).
* Every new policy keeps the v7b reference gait, so the robot-side controller must reproduce `_ref_offsets()` with that
  run's `ref_*` values from `config.json` — including `ref_turn` (foot-yaw sweep on the vertical-axis `hip-roll` joint).
### Squat ↔ stand (`squat_env.py`, trained from scratch, 10M steps)
| policy | skill | deploy files | result | notes |
|---|---|---|---|---|
| **squat_v1** ★ | squat down to a commanded depth (0–1) and stand back up | `runs/squat_v1/final_model.zip` / `runs/squat_v1/vecnormalize.pkl` / `runs/squat_v1/config.json` | depth 1.0: knee 83° (= ref), COM 0.75·h0; tilt ≤ 0.8°, feet never lift, COM within 3 mm of the feet centre fore-aft, 10 J per full squat cycle, 0 falls (with obs noise) | 4M checkpoint was already as good (`ckpt/ppo_3999984_steps`). Depth capped by the MJCF knee limit 90°. Obs is 64-dim (different from walking): base 60 + [depth cmd, ref depth, direction, move progress]. |

Squat reference + reward (squat_env.py): depth d follows the command by min-jerk over 1.6 s; knee = 1.45·d, hip = −0.5·knee,
ankle = −0.5·knee (hip + ankle = −knee keeps torso upright and soles flat), arms forward by arm-roll −1.0·d.
Reward/step = 3·exp(−Σ(q_leg − q_ref)²/0.3²) + 2·exp(−((knee − knee_ref)/0.15)²) + exp(−(tilt/0.15)²)
+ exp(−(COM fore-aft offset/0.02)²) + 0.5·[both soles down] − 2·(feet lifted) − 5·Σ planted-foot speed² − 50·|v_COM,xy|²
− 0.05·|gyro|² − action rate/accel − 0.001·Σq̇² − 0.02·Σ|τ·q̇| − arm pose − torque²; fall −10.
Tool: `python squat_report.py --run runs/squat_v1 [--video squat.mp4 | --render] [--noise]`.

### Get up from the floor (29 Oct midday, written fresh: `getup_script.py`, `rollover_search.py`, `getup2_env.py`)
Scripted keyframe references found by search in sim, then a residual RL policy on top (same recipe as walking/squat).
| policy | skill | deploy files | result (sim, random lying starts, obs noise + friction randomisation) | notes |
|---|---|---|---|---|
| getup scripts (open-loop) | face-down → stand; face-up → roll over → stand | `../stance/keyframes/getup_script_prone_t22.json`, `../stance/keyframes/getup_script_rollover.json` (keyframes + durations; play with `../stance/getup_script.py --play` / `../stance/rollover_search.py --chain`) | open-loop: 75/80 single attempt; **with up to 2 retries 200/200** (97 face-up, 103 face-down) | no policy needed — simplest thing to try on hardware first |
| **getup2_v1** | same, closed-loop residual | `runs/getup2_v1/final_model.zip` / `runs/getup2_v1/vecnormalize.pkl` / `runs/getup2_v1/config.json` (+ the two script jsons it points to) | single attempt 75/80 (same as the script alone: RL adds little); **with retries (`retries=2`) 200/200**; face-down 4.7 s, face-up 8.6 s (median, standing held 1 s), peak joint speed ~3 rad/s, 68 J / 141 J per get-up | **side starts too** (`side_p`): 120/120 over face-up/face-down/left/right side with retries (sides: 58/60 single try for the script alone) — a side start uses the prone script if it is already mostly face-down, else rolls first. Retries: if not standing 1 s after the script and COM < 0.6·h0, detect face-down (chest axis down) → prone script, else roll over first | obs 80 = base 60 + reference offsets (18) + [progress, face-up flag] |

How it gets up (prone): push up on the hands → hands + feet → the arms swing back to THROW the COM over the feet (in any
balanced bent-over stance the hands are ≥ 11 cm off the floor: the arms are too short to keep support) → bent stance
(hips −2.0, knees ~1) → roll up. Face-up: one leg and arm swing across to roll onto the front (search limited the
vertical-axis hip twist to ±0.8 rad — the unconstrained search twisted the legs 180°), relax, then the prone get-up.
Reward of getup2_env (per step): 2·exp(−Σ(q−q_ref)²/0.5²) + 1·h·max(up_z,0) + after the script [3·standing +
exp(−(tilt/0.15)²) + exp(−(COM-over-feet/2 cm)²)] − action rate/accel − 0.001·Σq̇² − 0.01·Σ|τq̇| − 0.01·Σ(τ/τmax)²
− 2·[any joint > 6 rad/s]. Script search score: 2·h + up_z + [feet only] (last second) + max_t(h·up_z) + [feet-only
stance with h > 0.5 reached] − 0.5·[h < 0.3].

### Stand on one leg (`oneleg_env.py`, trained from scratch, 10M steps)
| policy | skill | deploy files | result (obs noise + friction randomisation, pushes) | notes |
|---|---|---|---|---|
| **oneleg_v4** ★ | on command: both feet / left leg / right leg — lifted leg TRULY in the air, arms free | `runs/oneleg_v4/final_model.zip` / `runs/oneleg_v4/vecnormalize.pkl` / `runs/oneleg_v4/config.json` | 0/4 falls with 0.15 BW pushes, lifted foot 4.3–4.4 cm up and touching nothing (0 %), tilt ≤ 3.9° | use this one. Fixed reference: lifted leg straightens + 0.1 rad outward (`--lean 0.25 --lift-knee 1.3 --free-abd 0.1 --free-contact-w 2`), self-collision on, arm penalties; fine-tuned from v3 |

Reference: ankle roll −g·0.3·s on both legs + true hip roll (MJCF `hip-yaw`) +g·0.3·s (g = +1 left stance), free leg
knee 1.0·l with hip/ankle −knee/2. Reward: 2·exp(−Σleg(q−q_ref)²/0.3²) + 2·exp(−(|COM−target|/1.5 cm)²) + 1.5·l·clip(clearance/2 cm)
− 2·[stance foot up] − 2·l·[free foot down] + exp(−(tilt/0.1)²) − 5·slip² − 0.05·gyro² − smoothness − 0.02·power − torque²; fall −10.
Tool: `python oneleg_report.py --run runs/oneleg_v1 [--noise] [--push-bw 0.1] [--video f.mp4 | --render]`.

**Self-collision audit (`collision_audit.py`)**: walking/running/squat policies were trained with self-collision OFF
(speed). Replaying them with it on: their arms never touch the body (0 %). All policies — and even the plain standing
pose (0.3 mm) — show torso (`base_link`) ↔ hip-pitch-bracket contact of 1–4 mm (up to 8 mm when the hips roll 0.3 rad);
this is most likely the convex-hull collision meshes being fatter than the real parts. **Check on the CAD / hardware that
the hip-pitch bracket clears the torso at ±0.3 rad hip roll** — if it really hits, the one-leg lean must be smaller.

<!-- NEW_POLICIES -->

## What was added to train these (walk_env.py, all on top of the walk_v7b reward in WALK_NIGHT_REPORT.md)
* **Turning reference** (`--ref-turn 1.5`): the pelvis must turn ω·T per gait cycle (ω = yaw command, T = period). A planted
  foot is fixed in the world, so its hip yaw (foot relative to pelvis) sweeps +Y → −Y over stance and the swing leg resets it
  −Y → +Y (smoothstep), with Y = ref_turn · ω · stance_frac · T / 2 (clipped ±0.35 rad). Open-loop with zero policy this alone
  spins Johnny at 0.54 rad/s for a 0.6 command. Applied to the joint that really rotates about the vertical axis
  (MJCF name `hip-roll`).
* **Backward**: the existing thigh sweep A = ref_stride·vx·T/(2·0.137 m) simply changes sign; the stride reward counts
  backward steps when vx < 0. RL learned the rest (v7b alone managed −0.013 m/s; omni −0.14 m/s).
* **Command modes** (`--cmd-mix`): each 2–4 s a mode is drawn: fwd 25 % (vx 0.3–1 × max, |yaw|<0.1), back 20 %,
  spin 20 % (vx 0, |yaw| 0.3–1 × max), arc 25 % (forward + turning), stand 10 %. Ensures every skill is practised.
* **In-place step reward** (`--inplace-step-w 0.5`): when |vx cmd| < 0.03 (spinning) a clean step (foot up ≥ 0.15 s) earns
  0.5·stride_w if it lands within 3 cm of where it lifted off (no drifting) — otherwise the stride reward would be 0 and
  the robot would twist on planted feet.
* **Flight penalty weight** (`--flight-w`): −w per step with both feet up (2 for walking, 0.5 run_v1, 0 run_v2).
* **Arm tracking** (`--arm-track-w`, `--arm-track-pitch`, `--arm-track-sigma`): + w·exp(−Σ(q_arm − q_ref)²/σ²) over arm-roll
  (and arm-pitch). Needed because the residual cancelled half of the reference arm swing. σ 0.15 was too narrow to pull
  arms that sat 0.6 rad out (omni_v2: no gradient) → omni_v3 uses σ 0.5.
* **Energy** (omni_v1e/v2/v3): −0.1 · Σ|τ·q̇| (W) over arm pitch/elbow + hip-yaw, arm-roll exempt (same as walk_v7d): −35–45 % J/m.
* Fine-tuning: `--init-model/--init-stats` copy the parent policy and VecNormalize stats, `--lr 1.5e-4`, exploration std reset to e^−2.
  Exact commands: `launch_v8.sh` (no arg = omni_v1, omni_v1e, run_v1; `run_v2`, `omni_v2`, `omni_v3` for the later rounds).

## Tools
* `python motion_report.py --run runs/<r> [--model zip --stats pkl] [--cmds "vx,vy,yaw;..."]` — per-command speed, yaw rate,
  stride, cadence, support, arm swing/arms-out, power, J/m or J/rad, mean |τ|.
* `python showreel_skills.py --video videos_e1/showreel_10_skills.mp4 [--only walk,run,back,turn,curve,squat,push,getup,sit,side]` — the 10-skill reel on johnny_e1.
* `python check_registry.py` — verifies this file: every listed path exists, and each recommended policy loads (obs/action
  sizes match), runs and does its skill `--e1` runs the same smoke tests on the current-robot policies.

## Electronics model (descriptor3.xml, 29 Oct evening)
`add_electronics.py` + `electronics.json` add the Pi 4B (+fan), 5 V buck, IMU, 2× FE-URT-1 and wiring as boxes on the torso
→ `descriptor3.xml` beside descriptor2 (removed again at the owner's request — regenerate with `python add_electronics.py`; +132 g, +5.4 %; COM +3 mm back, +5 mm up). Masses are estimates, positions placeholders.
`python check_registry.py --xml <descriptor3.xml>`: walk / omni / run / squat / one-leg all still pass unchanged.
**Get-up FAILS on descriptor3: 0/20 single attempt (descriptor2: 19/20)**, prone and supine, with or without the Pi box colliding
→ it is the mass/COM change, not the backpack. The open-loop get-up scripts are tuned to the exact mass: re-search them
(CEM averaged over randomised mass/COM) on the final model before deploying a get-up.
