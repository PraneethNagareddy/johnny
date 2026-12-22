# Johnny on the electronics model (johnny_e1): night of 17 Nov 2026

*Work in progress. The owner removed the 07:00 cutoff at 04:40; work continues.*

## 1. The new model
- CAD export: `~/urdf/with-electronics/johnny_with_electronics/johnny_with_electronics.xml` (acdc4robot).
  It contains bodies and inertias only: no floor, free joint, actuators or sensors, collisions off and dt 2 ms.
- `rl/build_sim_model.py` builds `johnny_e1.xml` next to the export. It copies descriptor2's sim setup:
  defaults, 5 ms timestep, the 18 position servos (kp 17, ±3 N·m) and the accelerometer + gyro. The IMU site moves to
  the real ICM-45686. Structure and battery pack collide; the electronics inside the shell are visual only.
- Kinematics (joint axes, ranges, positions) are identical to descriptor2.

| Design | Mass | Feet (each) | Battery |
|---|---|---|---|
| 1. descriptor2 (all earlier training) | 2.430 kg | 275.5 g (wrong material) | 6 × 21700 (3S2P, 408 g), high at the front of the chest |
| 2. descriptor2, feet fixed | 1.966 kg | 43.5 g | same as 1 |
| 3. johnny_e1 (all electronics) | 2.062 kg | 43.5 g | 3 × 21700 (3S1P, 204 g), in a holder **low at the back** (owner: deliberate, to save weight) |

Design 3 adds the battery holder (80 g), Daly BMS (50 g), Pi 4 (46 g), BMS holder (13 g), servo hubs, PDB, FE-URT,
connectors and IMU (about 60 g together), and the torso shell is +31 g.
**Its COM sits 11 mm behind the centre of the feet** (designs 1 and 2: about 0) and is 214 mm high. The battery holder hangs about 25 mm below
the torso shell, between the hips.

## 2. Servo load (STS3215, about 2.94 N·m stall at 12 V)
Measured in simulation with the same policies on all 3 designs (`|actuator force|`):

| Motion (design 3) | Busiest joint | Peak | RMS | Comment |
|---|---|---|---|---|
| Walk 0.15 m/s | knee | 2.42 N·m (82 %) | 1.41 N·m (48 %) | OK; knees will run warm on long walks |
| Walk | hip pitch | 2.20 | 1.04 | OK |
| Squat | hip pitch | 1.01 | 0.38 | easy |
| One leg | hip roll (`hip-yaw` in MJCF) | 2.58 (88 %) | 1.04 | tight, OK for short holds |

Design 3 is easier on the servos than design 1 (one-leg hip roll is above 80 % of stall for 11 % → 1 % of the time). Arm-roll RMS of 1.4 N·m while
walking is the servo chasing the arm-swing target, not load; on hardware, reduce the swing gain.
**Not yet measured: get-up (the hardest motion).** The sim servo model (kp, damping, friction) has not been identified on a real STS3215.

## 3. Old policies on design 3 (before retraining)
`check_registry.py --xml johnny_e1.xml`: walk_v7b, walk_v7d, omni_v1e, squat_v1 and oneleg_v4 pass; omni_v4, omni_v3, run_v1, run_v2 and
get-up (face-up and face-down) fail. Gotcha: walk_v7b walks fine when it starts already moving, but **falls when going from standing to walking**.

## 4. Retraining (fine-tuned from the best descriptor2 policy of each skill, same rewards)
Launcher: `rl/launch_e1.py` (replays each parent's `train_args.json` with `--xml johnny_e1`, init from the parent, lr 1.5e-4, log_std -2).

| Run | Parent | Steps | Status |
|---|---|---|---|
| walk_e1 | walk_v7b @14M | 16M | **done**: 0.145 m/s at a 0.15 command; 11.9 cm strides, 2.44 steps/s, 22.4 mm clearance, 100 % L/R alternation, 17 % double support, 0/3 falls; stand→walk 5/5 |
| omni_e1 | omni_v4 | 16M | **done**: fwd +0.147, back −0.139 m/s, spin 0.62 rad/s, arc OK; gait 11.9 cm fwd / 9.8 cm back strides. **Regression: falls when stopping after walking backward** (arc>spin>back>stop 4/10, stand>back>stop 1/10; omni_v4 on descriptor2 0/10) → omni_e1b |
| run_e1 | run_v2 | 14M | **done**: 0.327 m/s at a 0.35 command, 19.7 cm strides, 3.22 steps/s, 31 mm clearance, 11 % double support, 0/3 falls (run_v2 fell within 1 s on e1) |
| squat_e1 | squat_v1 | 6M | **done**: tracks depth 0.5/0.75/1.0 (knee 42/63/83°, ref 42/62/83), tilt ≤ 1.5°, COM fore-aft ≤ 0.4 cm, 0 falls |
| oneleg_e1 | oneleg_v4 | 6M | **done**: either leg 6 s with the free foot fully in the air, 3.9 cm clearance, sway < 0.5 mm, tilt ≤ 2.8°, 0/3 falls even with 0.1 BW pushes |
| getup2_e1 | from scratch on the e1 scripts | 15M | **failed: 0/20 stand** (face-up 0/14, face-down 0/6); RL on top of a script that never reaches an upright crouch was not enough |
| **omni_e1b** | omni_e1 | 8M | round 2: cmd mix stand 0.2 / back 0.25 (was 0.1 / 0.2), full command range from the start. **Fixed: 0/10 falls on all 5 transition sequences**; fwd 11.7 cm / back 9.7 cm strides, 0/3 falls. **Use this instead of omni_e1.** |

## 5. Get-up on design 3: what we learned
- The old face-down script scores 0.2 (5.8 on descriptor2). Its throw now **overshoots backward**, and the robot lands sitting on the
  battery holder, then rolls onto its back.
- Searches seeded from the old script, from scratch, from the "throw" guess and from a mass-morph (homotopy) all stall at 1.2–1.4
  (a stand scores about 3.9–5.8). The homotopy broke at the first 10 % step: the old script was a knife-edge throw.
- Not the holder's shape: with holder collisions disabled it still fails.
- A static crouch IS holdable on e1 (deep crouches with an ankle share ≥ 0.4 are stable). What failed is the transition from the floor up into the crouch.
- Longer arms would not help unless about 13 cm longer: in every balanced crouch the hands are 13.1 cm above the floor (the arms are 11.7 cm).
- Face-up roll-over re-searched on e1 (`runs/getup_scripts/getup_script_rollover_e1.json`): 6/10 starts roll onto the front.
- getup2_e1 = RL corrections on top of the best e1 face-down script (`getup_script_prone_e1.json`, which reaches the feet
  head-down, then the torso swings up too far) + roll-over with up to 2 retries.
- If get-up is still failing in the morning, next options: test in sim moving the battery pack forward/up, and/or chain the
  sit→stand script (section 6) into get-up.

## 6. New skills asked for tonight: sit down and stand up from sitting (`rl/sit_script.py`)
- First sit search (`--task sit`): sits legs-out, torso upright, on the battery holder + feet, 9/10 unseen starts.
  The owner found the motion unnatural (it leans back almost lying, then sits up).
- `--task sitc` (human-style): crouch → hands to the floor → hips down → slide the feet out. Penalty for leaning back
  > 30° at any time, bonus for hand support during the transition and for straight legs at the end.
  **v1 of that score was reward-hacked** (03:00): the motion fell onto its back and elbows (torso upside down) for 5 s, collecting the
  hand-contact bonus, then flipped up into the sit. Kept as `runs/sit_script_sitc_e1_v1hacked.json`. v2: backward lean
  > 27° and torso below 60° from vertical are heavily penalised at any time, and hand support only counts with the torso upright.
  The hand-made guess now scores −8…−14 (it tips back). Search re-run (`runs_sitc_search_e1v2*.log`).
  **v2 result (03:06, `runs/sit_script_sitc_e1v2.json`)**: an honest crouch-sit. Over ~4 s it crouches (knees 75–80°) with the torso
  upright or leaning slightly forward, never back (max backward lean 0.43); then it lowers onto the battery holder and stretches the legs
  out, seated upright. Works on 9/10 unseen starts. Limits: the last ~12 cm is a drop (peak 0.8 m/s, like falling 3 cm), and **the hands
  never reach the floor**: the arms are too short (see section 5). v3 (running): refined with a 2× landing penalty and 8 starts.
  Stand-up search from the v2 seated pose started 03:08 (`runs_sitstand_e1.log`).
- v3 (2× landing penalty, 8 starts): not better (2.7–2.9, still 1/10 fails). **Keep v2** (`runs/sit_script_sitc_e1.json`).
- **Stand up from sitting: not physically reachable on this design (03:25).** CEM: 0.37 on every start (barely moves).
  Physics check: in every seated pose (hips fully folded, knees at the 90° limit, arms reaching forward), the **feet stay 12–17 cm in front of
  the COM**. Johnny sits on the battery holder, which is behind and below the hip joints, so its weight sits far behind the feet.
  With the knee limit raised to 137° in a copy of the model (the shin then hits the thigh at about 128°), the gap is still 10–13 cm.
  A human gets up from the floor by rolling forward onto hands and knees first; for Johnny that leads into the face-down get-up,
  so **sit → stand depends on get-up working**.
- Battery-placement experiment for get-up (03:27): two copies of e1 with the battery pack (holder + 3 cells, 284 g) moved
  (A) up 68 mm and forward 67 mm, toward where the old front cells were: COM 2 mm behind the feet (was 11 mm); (B) up 68 mm only.
  Fresh get-up searches on each (`runs_getup_pack*.log`). **Neither fixes get-up**: A reaches 0.85–1.54, B 1.13–1.45 (a stand is ~4–5.8).

### KEY FINDING: get-up only ever worked because the feet were 6× too heavy
| Model | Old get-up script (t22), 5 starts |
|---|---|
| descriptor2, 275 g feet (wrong CAD material) | **5.81**: stands every time |
| descriptor2 with the real 43.5 g feet, everything else identical | **0.47**: fails every time |
| e1 with the pack moved forward + feet set back to 275 g | 2.5 |
So the electronics did not break get-up: **it has never worked with Johnny's real feet.** The heavy feet anchored the legs
during the arm throw. Foot-mass sweep on the real e1 (100 / 150 / 200 g per foot), old script: 1.5 / 1.6 / 1.75 (fails); CEM
re-searches (`runs_getup_feet*.log`): best 1.59 / 1.92 / 1.96, **no stand even with 200 g feet**. The old success needed both the
heavy feet AND all 6 cells high in the chest. Foot ballast alone is not a fix.
- Then `--task stand` from the end of the best sit (score = the get-up score).
- **Hardware note: when seated, Johnny sits on the battery holder.** It needs to take the load (or add a skid/pad).

## 6b. Wide standing stance fixed (morning)
walk_e1 stood with its feet 29–30 cm apart (legs spread about 23° each at the MJCF `hip-yaw` joint); omni_e1b at 21 cm; rest width = 12 cm.
Cause: the only posture term in the walk reward (0.3·exp(−|q_err|²/1.0)) is far too loose; spreading the legs cost about 0.08/step, while a
wide base earns the tilt/heading terms and saves the gyro/action penalties. walk_v7b on descriptor2 already did it (21 cm).
Fix: `walk_env.py` option `stance_w` (standing only): `stance_w·exp(−((w − w0)/0.03)²)`, w = sideways foot distance in the torso
frame, w0 = rest width. Fine-tuned 6M steps with stance_w 2: **walk_e1b** stands at 11.9–12.0 cm, **omni_e1c** at 12.0–12.7 cm. Gait unchanged;
omni_e1c 0/10 falls on all transition sequences. Trade-off: standing under 0.2 BW pushes 10/10 → 7/10 (walk) and 9/10 (omni);
0.1 BW still 10/10. These policies never trained with pushes; push training would fix it.
**Stand-still test (60 s, natural 12 cm stance):** servos only, holding the rest pose: stands (tilt ≤ 3.2°), also with ±0.02 rad
target jitter and with 0.3 N·s nudges forward or back, so the rest stance is passively stable despite the COM being 11 mm behind the foot centre.
walk_e1b 3/3 and omni_e1c 3/3 stand 60 s, COM drift < 1 mm, no jitter. walk_e1b holds a constant lean about 5° more than rest (8.3° vs 3.2°).
**Current best: walk_e1b, omni_e1c, run_e1, squat_e1, oneleg_e1.** Showreel v2: `videos_e1/showreel_e1_v2.mp4`.

## 6c. GET-UP WORKS on the real design (morning, `lunge_script.py`)
Asymmetric keyframes (each leg separate: hip/knee/ankle/abduction + arms), CEM. Search from a tall kneel (`--start kneel`); the e2ccc
run broke through at iteration ~45 (earlier runs stalled at ~2.0 = up on one foot, then fell). Script:
`runs/getup_scripts/kneel_to_stand_e1.json` (4.9 s). Motion: tall kneel → tips forward onto elbows + knees → rolls onto its right side →
gets the feet under itself from the side → up on the right foot → both feet, stands upright in the natural 12 cm stance.
**Kneel: 10/10 stand. Face-down (prone): 58/60 = 97 % stand (38/40 + 20/20 on fresh seeds), same script unchanged.**
Face-up: direct search failed (~0.4). Chained `--start supine_roll` (e1 roll-over script, then this get-up): **27/40 ≈ 68 % stand**.
A CEM refinement for the chained start (`runs/lunge_script_suproll.json`) overfit: face-up 14/20 (same), prone 17/20, kneel 9/10 → **not used**.
Sit → stand from the crouch-sit (`--start seated`): seeded and from-scratch searches stalled at 1.41 / 0.42 → not solved yet.
Hand-supported slow get-up (owner idea, hands-and-feet squat, then lift the hands): statically impossible; in every crouch balanced on the
feet the hands are ≥ 13.1 cm off the floor (≥ ~9 cm with +4 cm arms). 300-pose sweep: 1–2 hands+feet poses, 0 stay up after lifting the hands.
**Retries** (`lunge_script.py --retries N`: after each try, if face-up roll over, then rerun the get-up script): face-down 30/30 (5.9 s);
face-up 19/30 → **26/30 = 87 %** with 2 retries (median 9.6 s); 4 retries add nothing. The 4 failures are all one stuck pose: flat on the back,
cradled on the battery holder, where the roll-over can't tip it. A roll-over re-search on 8 starts collapsed (−1.0, no roll) → not fixed yet.
**Sit → stand works (owner idea "via face-down"): sit → lie back → roll → get-up, 2 retries: 18/20 = 90 %** (`videos_e1/sit_to_stand_e1.mp4`).
A direct opening search from sitting (`--then`, 3 frames) and direct sit→stand searches failed (≤ 1.4).
**Open-loop sensitivity to servo error** (face-down, 2 retries, kp/damping/armature/friction/torque each ×U(1±r)): ±10 % 19/20,
±20 % 15/20, ±30 % 10/20 → an RL residual is needed before hardware.
`getup2_env.py` now takes `script_kind="lunge"` (per-leg keyframes, clipped per keyframe like lunge_script) and `servo_rand`;
the zero-residual check in the env matches the script tool (face-down 10/10, face-up 7/10).
**getup3_e1** (running): residual RL on kneel_to_stand_e1 + rollover_e1, 50 % face-up, 2 retries, servo ±20 %, 15M steps.
+4 cm forearms: the current script fails on that model (1/20; open-loop scripts are tuned to the exact arm); fresh searches running.
Works identically on e1 (90° knee) and e2 (97°); max knee used 92.5°. The key was the asymmetric sideways route, not heavy feet or knee range.
Knee limit: thigh-side knee rigid bracket meets the ankle-pitch rigid bracket at ~100°, the knee servo body at ~103° (mesh vertex check,
`videos_e1/knee_limit_collision.mp4`). `johnny_e2.xml` = e1 with the knee at 1.70 rad (97°, 1 mm clearance), via `build_sim_model.py --knee-max`.

## 7. Arm length (owner question, morning)
Johnny's **forearm + hand is too short**, not the upper arm: upper arm 6.9 cm, forearm + hand 4.8 cm, so the whole arm is 11.7 cm and
the hanging tip reaches only hip level. Humans: forearm + hand ≈ 1.4 × upper arm, and the fingertips hang at mid-thigh.
Recommended: **~15–16 cm total (lengthen the forearm/hand by ~3.5–4.5 cm)**; mid-thigh fingertips = 14.7 cm, human ratio = 16 cm.
Body: height 34.8 cm, shoulder 32.3 cm, hip 21.0 cm, knee 14.1 cm; long torso (11.3 cm hip→shoulder) on short legs (13.1 cm).
Effect: better looks and arm swing. Not enough for a soft sit or a hand-supported get-up: that needs +10–13 cm. During the
sit drop the hands stay 1.5–3 cm above the battery holder all the way down; +5 cm arms would touch with the seat at ~5 cm
(0.7 m/s), +10 cm at ~10 cm (0.3 m/s). Shoulder servo limit on the hands with 22 cm arms is about 14 N/arm against 20 N body weight.
Cheaper fix for the hard sit landing: padding/skid on the battery holder, or RL corrections to brake the last 12 cm.

## 8. Files changed / added tonight
`build_sim_model.py` (new), `launch_e1.py` (new), `sit_script.py` (new), `train_squat.py` (+ `--init-model/--init-stats`),
`getup_script.py` (`JOHNNY_XML` env var), `rollover_search.py` (`--roll`), `gait_report.py` + `showreel.py` (`--xml`),
`check_registry.py` (`--e1`), `showreel_e1.py` (new: captioned skills reel; camera follows heading). Old descriptor2 get-up scripts backed up in `runs/getup_scripts_desc2_backup/`.
Videos: `rl/videos_e1/`. **Showreel: `rl/videos_e1/showreel_e1.mp4`** (walk_e1, omni_e1b, run_e1, squat_e1, oneleg_e1, crouch sit-down; no falls).

## 6d. Get-up RL corrections (getup3_e1) and +4 cm forearm test — 2026-11-17

`getup3_e1`: PPO residual on top of kneel_to_stand_e1 (+ roll-over for face-up), servo params randomised ±20% each
episode, 2 retries, 15M steps. Eval: `getup2_report.py --run runs/getup3_e1 --n 40 --servo-rand R [--zero]`
(40 starts; the env's start mix came out 29 face-up / 11 face-down).

| servo error | script alone (face-up / face-down) | script + RL (face-up / face-down) |
|---|---|---|
| none  | 24/29, 11/11 (35/40) | **29/29, 11/11 (40/40)** |
| ±20%  | 23/29, 10/11 (33/40) | **29/29, 11/11 (40/40)** |
| ±30%  | 12/29, 5/11 (17/40)  | **28/29, 10/11 (38/40)** |

Same timing as the script (face-down 4.9 s, face-up 7.6 s to a held stand). Peak joint speed 2.5–3.0 rad/s, the same
as the script. The RL also fixes most of the "cradled on the battery holder" face-up failures through retries.
Video: `videos_e1/getup_rl_e1.mp4`.

+4 cm forearm (`e1_arm4.xml`): two fresh CEM searches from kneeling reached 5.00 and 2.17 (current arms: 5.84).
Best script stands 4/20 from kneeling and 6/20 from face-down with retries, against 10/10 and 58/60 for the current arms.
**Longer forearms do not help this get-up**; the sideways lunge route does not need the hands much. Keep the current
arms for function. A longer arm would only be a looks choice, and it would need the get-up re-searched and retrained.
Video: `videos_e1/arm4_kneel_getup.mp4`.

## 6e. Ten-skill showreel, sidestep (new) and push recovery — 2026-11-17 afternoon
Showreel: `videos_e1/showreel_10_skills.mp4` (148 s), made by `showreel_skills.py`. Every segment ran without a fall.

| # | skill | policy | note |
|---|---|---|---|
| 1 | walk forward | walk_e1b | 0.15 m/s |
| 2 | fast walk | run_e1 | 0.33 m/s; no flight phase, so not a true run |
| 3 | backward | omni_e1c | −0.11 m/s |
| 4 | turn in place L/R | omni_e1c | ±0.6 rad/s |
| 5 | curve L/R | omni_e1c | yaw 0.2/0.4/0.6 rad/s at 0.15 m/s → radius 0.75/0.38/0.25 m |
| 6 | squat + stand | squat_e1 | full and half depth |
| 7 | push recovery | omni_e1d | 0.15 BW × 0.15 s (0.46 N·s), 4 directions, standing and walking |
| 8 | get-up | getup3_e1 | face-down and face-up |
| 9 | sit + stand up | sit_script sitc → lunge get-up with retries | stands on the 2nd attempt in the clip |
| 10 | **sidestep** (new) | **omni_e1s** | ±0.08 cmd → ±0.06 m/s measured, 0/20 falls, feet ≥ 5.8 cm apart |

**Sidestep (omni_e1s)**: `walk_env.py` gained `ref_side` (sideways leg sweep on the abduction joint "hip-yaw";
+hip-yaw moves the foot right, ankle-roll = −hip-yaw keeps the sole flat), a `side` command mode and `min_width_w`
(penalty per cm the feet come closer than 7 cm). Fine-tuned 12M from omni_e1c. The lateral-command obs std in
omni_e1c's VecNormalize was 0.02, so a sidestep command would have hit the ±10 clip. It was widened to 0.12
(`vecnormalize_vyfix.pkl`). Forward, backward, spin and arc are unchanged (0/30 falls, same tracking).

**Push recovery** (`evals/push_side_eval.py`, 5 seeds × 4 directions; 1 BW = 20.2 N, push 0.15 s on the torso):

| policy | standing 0.15 / 0.20 / 0.25 BW | walking 0.10 / 0.15 / 0.20 / 0.25 BW |
|---|---|---|
| omni_e1c (no push training) | 20 / 15 / 12 | 17 / 10 / 10 / 0 |
| omni_e1d (pushes ≤ 0.3 BW)  | 20 / 15 / 14 | **20 / 20** / 10 / 0 |
| omni_e1s (sidestep)         | 15 / 15 / 15 | 15 / 10 / 10 / 0 |

The weak direction is a shove from the FRONT, which falls backward: the COM is 11 mm behind the foot centre. omni_e1s
fails it even at 0.1 BW. Running: **omni_e1t** = omni_e1s + pushes 0.3 BW with magnitude U(0.4, 1)
(`--push-min-frac 0.4`), aiming at one policy that does everything.

## 6f. Lighter 3D-printed parts (PLA, 25% infill) — do the policies still work?
Printed parts in the model: torso `base_link` 232 g, battery holder 80 g, feet 2 × 43.5 g, BMS holder 13 g, for a total
of **412 g (20% of 2.062 kg)**. `print_mass_variant.py --scale S` scales the mass and inertia of those bodies only and
keeps each part's COM. Infill-printed parts usually weigh 50–70% of solid, because walls and top/bottom shells carry
most of the mass.

| model | mass | COM shift | get-up RL (±20% servos) | sit→stand | walk / omni / sidestep / push |
|---|---|---|---|---|---|
| e1 (CAD) | 2.062 kg | – | 40/40 | 19/20 | 0 falls; push numbers as in 6e |
| printed 60% | 1.897 kg | 1.4 mm fwd, 1.1 mm up | 40/40 | 16/20 | unchanged |
| printed 45% | 1.835 kg | 2.0 mm fwd, 1.5 mm up | 40/40 | **8/20** | unchanged |

Only the open-loop sit→stand (scripted sit + lunge get-up, no feedback) is sensitive. Plan: weigh the printed parts (or
take the slicer's gram estimate), build the model with real masses, re-run these checks (~10 min). Only if sit→stand
drops, re-search its script or train it with mass randomisation.

**omni_e1t result** (omni_e1s + pushes 0.3 BW, magnitude U(0.4, 1), 12M): **one policy for fwd/back/turn/curve/sidestep/push**,
0/30 falls on all commands. Standing pushes 0.15/0.20/0.25 BW survive 20/15/10 of 20; walking pushes 0.10/0.15/0.20/0.25
BW survive 20/18/15/0 of 20 (omni_e1d: 20/20/10/0). Sidestep is slower than omni_e1s: ±0.08 cmd → ±0.045 m/s (omni_e1s 0.06).
**Shoves from the front ≥ 0.2 BW still fail in every policy.** 0.61 N·s on 2 kg is Δv ≈ 0.3 m/s backward. The capture
point is then ~4 cm behind the COM, past the heel, so only a quick step backward can save it, and no policy has learned
one. Next step if wanted: a push round with mostly front shoves, and a reward for a backward recovery step.

## 6g. Feet touching (fixed) and folder cleanup — 17 Nov afternoon
Walking trains without self-collision, so the feet overlapped (convex hulls) in walk_e1b fwd (39% of steps, 13 mm),
omni_e1c turns and curves (up to 14 mm) and run_e1 (13 mm). The `min_width_w` penalty fixes it: **omni_e1t** 0 contacts in
all 8 modes (min gap 1.5–14 mm), **run_e1b** (run_e1 + min_width_w 1, 8M) 0 contacts, min gap 9 mm, same gait.
Tools: `evals/leg_contact_audit.py`, `evals/foot_gap.py`. The showreel now uses only these.
Cleanup: see the layout table in CLAUDE.md. Registry `SIM2REAL_POLICIES.md` now opens with the current-robot policies;
`check_registry.py` and `check_registry.py --e1` both pass (33 paths, all smoke tests).


### 6h. Seated scoot for magnetic docking (17 Nov)
Connector is on Johnny's back (middle, vertical). Plan: walk backward to ~17 cm in front of the dock, sit (the sitc sit
itself moves the back 16–18 cm backward, ±1 cm; seated back surface 2–11 cm above the floor), scoot back the last cm,
charge seated; undock = scoot forward, stand up. `stance/scoot_script.py` (CEM over cyclic keyframes from the seated pose;
score = progress speed − drift − heading change − lying back − not seated − thrashing).
- Seated, 80 % of the weight is on the battery holder and friction is 0.8 everywhere, so a symmetric leg push only slides
  the feet. Symmetric backward searches either moved < 1 cm or found a fast gait (50 cm / 4 cycles) that SPINS 55–67°
  (model left/right asymmetry amplified; a steering asymmetry on hip pitch/knee could not separate turn from progress).
- Backward that works: alternating "bottom walk" (`--alt`: per-leg hip/knee/ankle/abduction + per-side arm roll, second
  half of the cycle = mirror image) → `scoot_back.json`: 10–12 cm per 4 cycles, yaw ≤ 4.5°, lateral ≤ 2.5 cm, 8/8 seeds.
- Forward (symmetric heel pull, rocks back to up_z 0.5) → `scoot_fwd.json`: 15–21 cm per 4 cycles, yaw ≤ 6°.
- Chain sit → back → fwd → stand (lunge script with retries): 3/3, stands on the 2nd attempt. Showreel segment
  `--only scoot` → `videos_e1/scoot_dock_undock.mp4`.
