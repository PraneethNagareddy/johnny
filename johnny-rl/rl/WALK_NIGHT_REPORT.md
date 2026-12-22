# Walking policy — overnight report (29 Oct 2026, 00:45 → 03:00)

Goal (from Praneeth): human-like gait — slow is fine — with **measurable strides**, no minute hops, moving forward;
standing as calm/jitter-free as getup_v5. Hard stop: all training is killed at 03:00 by a background job.

## ★ Final summary (01:50, updated 02:40 with walk_v7d — see 'Efficient alternative' below)

**Best policy: `runs/walk_v7b`, checkpoint `ppo_13999944_steps` (14M)** — reference gait + learned residual, arms
hanging with human counter-swing. Video: `rl/walk_v7b_14M.mp4` (sent to the Claude app).

| command | speed | stride (same foot) | heading err | sideways drift | falls |
|---|---|---|---|---|---|
| 0.05 m/s | 0.069 | 5.7 cm | 0.7° | 1.3 cm | 0/4 |
| 0.10 m/s | 0.109 | 8.5 cm | 0.4° | 0.8 cm | 0/4 |
| 0.15 m/s | 0.145 | 11.1 cm | 0.5° | 1.2 cm | 0/4 |
| 0.20 m/s | 0.173 | 13.2 cm | 0.6° | 1.3 cm | 0/4 |
| stand | 0.001 | — | 4.1° | 1.5 cm | 0/2 |
(with sensor noise + floor-friction randomisation; 10 s per episode)

Gait @0.15 m/s: 2.33 steps/s, ~21 mm swing clearance, **100 % L/R alternation, 85 % single / 15 % double support,
0 % flight** (no hops). Arms: pitch ≈ ±1.4 rad (down at the sides), roll swing 0.53–0.64 rad peak-to-peak,
counter-swing correlation 0.87. Torso lean ~9° while walking, ~4.6° standing; no servo above 2.9 Nm ever.
Energy ≈ 184 J/m actuator work (mostly the simulated motor damping; ~20 J/m reaches the body), CoT ≈ 7.7 (or ≈ 0.8 counting only useful work).

```
cd /Users/nagareddy/PycharmProjects/johnny-rl/rl
# watch it (add --speed 0.5 for slow motion, --vx 0.05/0.1/0.2, --yaw 0.2 to turn, --vx 0 to stand)
../.mjvenv/bin/mjpython eval_walk.py --run runs/walk_v7b --model runs/walk_v7b/ckpt/ppo_13999944_steps.zip \
    --stats runs/walk_v7b/ckpt/ppo_vecnormalize_13999944_steps.pkl --vx 0.15 --render
# numbers
../.mjvenv/bin/python gait_report.py   --run runs/walk_v7b --model runs/walk_v7b/ckpt/ppo_13999944_steps.zip --stats runs/walk_v7b/ckpt/ppo_vecnormalize_13999944_steps.pkl --vx 0.15
../.mjvenv/bin/python energy_report.py --run runs/walk_v7b --model runs/walk_v7b/ckpt/ppo_13999944_steps.zip --stats runs/walk_v7b/ckpt/ppo_vecnormalize_13999944_steps.pkl
```

**Runner-up / efficiency study: `runs/walk_v7c` @12M** (energy penalty on arms + hip-yaw): **112 J/m (−39 %), CoT 4.7**,
torso lean 5.5°, same 0 falls — but the arm swing shrank (0.16–0.37 rad, corr 0.58), it is slower (0.144 m/s at a 0.2
command), drifts more (6.7 cm) and stands worse (lean 15°, jitter 0.19). **walk_v7d** keeps the penalty but exempts arm-roll — result below.

**Efficient alternative: `runs/walk_v7d` (finished 30M; `ppo_30000000_steps` = `final_model.zip`)** — v7c's
energy penalty but arm-roll exempt. Same gait quality, **~30 % less energy than v7b**:

| | walk_v7b @14M | **walk_v7d @30M** |
|---|---|---|
| speed @ 0.05 / 0.10 / 0.15 / 0.20 cmd | 0.069 / 0.109 / 0.145 / 0.173 | 0.067 / 0.103 / 0.135 / 0.165 |
| stride @ same | 5.7 / 8.5 / 11.1 / 13.2 cm | 5.8 / 8.4 / 10.7 / 12.8 cm |
| heading err / drift @0.15 | 0.5° / 1.2 cm | 0.8° / 2.6 cm |
| energy per metre / CoT @0.15 | 184 J/m / 7.7 | **130 J/m / 5.4** |
| mean \|τ\| all servos | 0.93 Nm | **0.72 Nm** |
| arm swing p-p / counter-swing corr | 0.53–0.64 rad / 0.87 | 0.47–0.72 rad / 0.50 |
| torso lean walking / jitter | 9.0° / 0.089 | **7.6° / 0.071** |
| standing lean / jitter | **4.6° / 0.064** | 6.7° / 0.155 |
| falls | 0/18 | 0/18 |
| gait @0.15 (no noise) | 11.1 cm, 21 mm, 100 %, 85 % single | 11.1 cm, 20 mm, 100 %, 85 % single |

Pick **v7b** for the most human-looking walk (strongest arm counter-swing) and the calmest standing; pick **v7d**
for hardware (less servo load and heat, lower torso lean, smoother walking) — its standing is jitterier, which a
follow-up could fix with a stronger anti-jitter term on stand commands. Video: `rl/walk_v7d_30M.mp4` (sent).
```
../.mjvenv/bin/mjpython eval_walk.py --run runs/walk_v7d --model runs/walk_v7d/final_model.zip \
    --stats runs/walk_v7d/vecnormalize.pkl --vx 0.15 --render
```

**What made it work** (details below): (1) servo damping/armature/friction — the MJCF joints were undamped springs;
(2) low exploration noise; (3) a clock-driven reference gait with a learned residual — pure RL never discovered
stepping (it shuffled, then stood still); (4) anti-shuffle slip penalty + stride reward so only real steps pay;
(5) arms lowered from the MJCF T-pose and counter-swung.

**Open items**: real-hardware parameters (kp 17, damping 0.64, armature 0.01 are guesses — measure an STS3215 and
randomise them); backward walking and turning not trained/evaluated yet; get-up still needs kneel/half-kneel starts.

## How to judge a policy
`gait_report.py` at a fixed 0.15 m/s command (10 s episodes, first second skipped):

| metric | human-like target | walk_v5 (old, shuffles) |
|---|---|---|
| stride (same foot, forward) | several cm, regular | 9.3 cm, irregular (IQR 5.7–13.2) |
| swing clearance | ~10–25 mm | 6.5 mm |
| L/R alternation | ~100 % | 52 % (random) |
| single support | > 50 % | 14 % |
| double support | ~20–40 % | 86 % |
| flight (both feet up) | ~0 % | 0 % |

```
cd /Users/nagareddy/PycharmProjects/johnny-rl/rl
../.mjvenv/bin/python gait_report.py --run runs/<run> --model runs/<run>/ckpt/ppo_<N>_steps.zip \
    --stats runs/<run>/ckpt/ppo_vecnormalize_<N>_steps.pkl --vx 0.15
```

## Changes common to all runs tonight (vs walk_v5)
- Servo dynamics (same fix that made getup_v5 stand without jitter): `--joint-damping 0.64 --armature 0.01
  --frictionloss 0.05` (descriptor2 has none → undamped joints), `--knee-min 0` (no backward knees),
  exploration std ≈ 0.135–0.165 (`--log-std-init`), `--ent-coef 0`.
- Foot "down" = lowest point < 4 mm (`--foot-down-h 0.004`), not exact contact.
- Stride reward (`--stride-w`): bonus at touchdown for forward foot travel since lift-off vs. target
  max(5 cm, |vx|·period), only if the foot was airborne ≥ 0.15 s.
- Commands: forward 0–0.2 m/s, small turns, no pushes; gait period 0.8 s, stance 60 %.

## Run log
| run | change | result |
|---|---|---|
| walk_v6 | the above | 2M: stood still. 4M: **shuffle hack** — 0.15 m/s with 0 steps, feet lifted 1–2 mm, knees straight, feet sliding |
| walk_v6b | + `--slip-w 10` (linear penalty on foot speed within 5 mm of floor), `--swing-w 3` | 2M: **stood still** (0 steps) — shuffle gone, standing became the optimum |
| walk_v6c | + weight-shift reward (`--sway-w 2`), swing-foot height tracking (`--foot-track-w 2`), sharper velocity reward (`--vel-sigma 0.08`), `--cmd-start 0.6` | 2M: stood still (COM sway only ±0.5 cm, feet ≤ 7 mm); 4M: falls 3/3, no steps → stopped |
| walk_v7 | **reference gait + learned residual** (see below), same rewards as v6c (`--sway-w 1 --sway-amp 0.02`) | **2M: walks** — 10 cm strides, 24.5 mm clearance, 100 % alternation, 75 % single support, 0 falls |

## Reward and penalty functions (walk_env.py, as used by walk_v6c)

Per control step (50 Hz, dt = 0.02 s) the reward is **r = Σ rewards − Σ penalties**, plus −5 once if Johnny falls
(torso up_z < 0.6 or COM < 0.6·h0; the episode then ends). Notation: command c = (c_vx, c_vy, c_yaw) in the robot's
heading frame; measured COM velocity (v_x, v_y) in the same frame; ω_z = yaw rate; φ ∈ [0,1) = gait-clock phase
(advances by dt/T, T = 0.8 s; left leg phase φ, right leg φ+0.5); stance fraction σ_s = 0.6 (a leg is meant to be
down while its phase < 0.6); "down" = foot's lowest point < 4 mm; values in brackets are tonight's weights.

### Rewards (what we want)
| term | formula | what it does / why |
|---|---|---|
| velocity tracking [2.0] | exp(−((v_x−c_vx)² + (v_y−c_vy)²) / σ_v²), σ_v = 0.08 m/s | 1 when walking at the commanded speed; falls off within ~8 cm/s. Sharpened from 0.15 so standing still no longer earns most of it. |
| yaw-rate tracking [1.0] | exp(−(ω_z − c_yaw)² / 0.3²) | turn at the commanded rate. |
| progress [1.0] | clip(v_x / c_vx, 0, 1) (only if \|c_vx\| > 0.05) | linear gradient toward moving the right way, even when far from the target speed. |
| turn progress [0.5] | clip(ω_z / c_yaw, 0, 1) (only if \|c_yaw\| > 0.1) | same, for turning. |
| heading hold [1.5] | exp(−(ψ_err / 0.15)²) | ψ_err = yaw minus a virtual reference walker's yaw that integrates c_yaw; keeps it walking straight (~9° scale). |
| cross-track [1.0] | exp(−(e_⊥ / 0.05)²) | e_⊥ = sideways offset from the reference walker's line; stay on the line (5 cm scale). |
| contact schedule [2.0] | mean over feet of [down_i == want_i], want_i = (phase_i < σ_s) | each foot down/up when the gait clock says so → alternating steps with ~20 % double support. |
| **stride** [8.0] | at a touchdown of foot i: clip(s · Δx_i / L*, 0, 1) if foot i was airborne ≥ 0.15 s, else 0; Δx_i = forward travel of the foot since lift-off, L* = max(0.05 m, \|c_vx\|·T), s = sign(c_vx) | the "measurable stride" term: pays only for real steps that land further forward; micro-hops (too short in the air) and shuffles (no travel) earn nothing. |
| swing clearance [3.0] | ½ Σ_i [swing_i ∧ other foot down] · clip(h_i / 0.02, 0, 1) | lift the swing foot ~2 cm, but only while the other foot is planted (so jumping doesn't pay). h_i = foot height above its standing height. |
| **weight shift** [2.0] | exp(−((y_COM − y*) / 0.015)²), y* = 0.03 · sin(2π(φ − 0.05)) | y_COM = COM lateral offset from the feet midpoint. COM sways ±3 cm over the planted foot in rhythm with the clock — the move that makes lifting the other foot possible. |
| **foot-height tracking** [2.0] | exp(−Σ_i (z_i − z*_i)² / 0.01²), z*_i = 0.02·sin(π s_i) during swing (s_i = swing progress 0→1), 0 in stance | dense guide: the swing foot follows a 2 cm arc, the planted foot stays down. |
| upright [0.5] | exp(−(tilt / 0.25)²) | torso near vertical. |
| leg pose [0.3] | exp(−Σ_legs (q − q_rest)² / 1.0) | mild pull toward the rest pose (avoids odd crouches). |

### Penalties (what we don't want)
| term | formula | what it does / why |
|---|---|---|
| flight (hop) [2.0] | 1 if neither foot is down | no hopping/jumping gaits. |
| **anti-shuffle slip** [10] | Σ over feet with lowest point < 5 mm of ‖v_foot,xy‖ (m/s), linear | a foot near the floor must not slide; walk_v6 cheated by sliding mm-high feet. Planted feet in real walking are still → ~0. |
| planted-foot slip [5.0] | Σ_i down_i · ‖v_foot,i‖² | older quadratic version of the same. |
| vertical bounce [0.5] | v_z² | no bobbing up and down. |
| body wobble [0.02] | ω_x² + ω_y² (gyro roll/pitch rate) | calm torso. |
| action rate [1.0] | mean_j (a_t − a_{t−1})² | smooth commands (anti-jitter). |
| action acceleration [0.5] | mean_j (a_t − 2a_{t−1} + a_{t−2})² | removes high-frequency buzz. |
| joint speed [0.0005] | Σ_j q̇_j² | no violent joint motion. |
| arm pose [0.02] | Σ_arms (q − q_rest)² | arms stay near rest unless useful. |
| torque [0.01] | Σ_j (τ_j / 3 Nm)² | energy / servo load. |
| fall [5.0, once] | when up_z < 0.6 or COM < 0.6·h0 | ends the episode. |

Smoothing that is not a reward: actions are low-pass filtered (EMA 0.6) and joint targets are rate-limited
(4 rad/s); servo torque falls linearly to 0 at 4.7 rad/s; joints have damping 0.64 N·m·s/rad, armature 0.01, friction 0.05.

Typical per-step values (0.15 m/s command): standing still ≈ 7.0; the v6 shuffle ≈ 3.4; a good walk ≈ 15
(→ ep_rew_mean ≈ 15k for a 20 s episode if it walked the whole time).

## Why a reference gait (walk_v7)
RL alone never discovered stepping: to lift a foot Johnny must first roll its weight onto the other foot, a coordinated
hip-roll + ankle-roll move that small exploration noise doesn't find (v6b/v6c stood still), and larger noise made it
fall/shuffle. A hand test showed it *is* physically possible: hip roll +0.3 & ankle roll −0.3 rad on both legs shifts
the COM ~2 cm onto the left foot and the right foot then lifts 16 mm with Johnny balanced (up_z 0.96).

So `walk_env.py` now has an optional clock-driven reference (`--ref-roll/--ref-lift/--ref-stride`); the policy's action
is a residual added on top (joint target = rest pose + reference(φ, command) + 0.4 rad · action). Per leg with phase p:
- stance (p < 0.6): thigh sweeps front→back, hip pitch θ = −A + 2A·p/0.6 (pushes the body forward);
- swing: s = (p−0.6)/0.4, knee = ref_lift·sin(πs), hip pitch = θ − knee/2 with θ = A − 2A·(3s²−2s³) (thigh back→front);
- ankle pitch = −(hip pitch + knee) keeps the foot parallel to the floor;
- both legs: hip roll = +ρ·sin(2πφ), ankle roll = −ρ·sin(2πφ) (weight onto the stance foot), ρ = ref_roll;
- A = ref_stride · c_vx · T / (2 · 0.137 m) so the stride grows with the commanded speed.

Open-loop (no policy at all) at c_vx = 0.1 m/s with T = 0.8 s, ρ = 0.25, lift 0.5, stride gain 0.5: survives 10 s,
21 counted steps, 93 cm forward (~0.09 m/s), median stride 6.1 cm. The policy's job is now balance and refinement,
not discovering how to step.

## Timeline
- 00:45 walk_v6c running; 03:00 kill switch armed.
- ~00:48 v6c 2M: standing still. Feasibility test: weight shift + single-leg lift works by hand.
- ~00:50 reference gait added and tuned open-loop (walks 10 s without a policy). v6c 4M: falls, no steps → stopped.
- ~00:51 walk_v7 launched (reference + residual).
- ~00:55 **walk_v7 2M passes every gait target**; video saved; training continues.

## Checkpoint log (gait_report @ 0.15 m/s, no noise)
| run @ ckpt | 10 s distance | stride | clearance | alternation | single / double support | falls |
|---|---|---|---|---|---|---|
| walk_v7 @2M | 1.20 m | 10.0 cm | 24.5 mm | 100 % | 75 / 25 % | 0/3 |
| walk_v7 @4M | 1.16 m | 9.4 cm | 23.2 mm | 100 % | 80 / 20 % | 0/3 |
| walk_v7 @6M | 1.25 m | 10.2 cm | 19.6 mm | 100 % | 78 / 22 % | 0/3 |
| walk_v7 @8M | 1.29 m | 10.4 cm | 16.2 mm | 100 % | 79 / 21 % | 0/3 |
| **walk_v7b @2M** (arms) | 1.05 m | 8.6 cm | 24.8 mm | 100 % | 76 / 24 % | 0/3 |
| **walk_v7b @4M** (arms) | 1.26 m | 10.3 cm | 22.9 mm | 100 % | 81 / 19 % | 0/3 |
| **walk_v7b @6M** (arms) | 1.35 m | 10.9 cm | 21.1 mm | 100 % | 79 / 21 % | 0/3 |
| walk_v7b @8M (arms) | 1.22 m | 9.9 cm | 22.4 mm | 100 % | 80 / 20 % | 0/3 |
| walk_v7b @10M (arms) | 1.32 m | 10.8 cm | 20.4 mm | 100 % | 83 / 17 % | 0/3 |
| **walk_v7b @12M** (arms) | 1.42 m | 11.5 cm | 20.0 mm | 100 % | 85 / 15 % | 0/3 |
| **walk_v7b @14M** (arms) | 1.46 m | 11.9 cm | 20.7 mm | 100 % | 85 / 15 % | 0/3 |
| walk_v7b @16M (arms) | 1.42 m | 11.6 cm | 21.6 mm | 100 % | 85 / 15 % | 0/3 |
| walk_v7b @18M (arms) | 1.39 m | 11.3 cm | 20.2 mm | 100 % | 86 / 14 % | 0/3 |

### Arms (requested before bed): walk_v7b
The MJCF rest pose has the arms in a **T-pose** (straight out sideways, 13.4 cm). `arm-pitch` raises/lowers them,
`arm-roll` spins them about their own length (no visible effect in the T-pose) and becomes the fore-aft swing once
they hang down. walk_v7b adds to the reference: arms down (`--ref-arm-down 1.4`: left pitch +1.4, right −1.4 →
hand 10.6 cm below the shoulder, 4.5 cm out, no contact with the body, also when standing) and human counter-swing
(`--ref-arm-swing 1.5`: left arm-roll = 1.5 × right thigh angle and vice versa; negative roll = hand forward, so the
left arm comes forward with the right leg). The arm pose penalty now measures distance from this reference.
walk_v7b runs alongside walk_v7 (12 envs; its checkpoints are named `ppo_1999992_steps` etc. because 12 envs
don't divide 2M evenly). At 2M: arms hang at pitch +1.37/−1.42 rad, roll swings 0.6–0.7 rad peak-to-peak, positively
correlated with the opposite hip (0.49 → counter-swing); heading error 3.1°, cross-track 3.2 cm, 0.107 m/s.
Video: `rl/walk_v7b_2M.mp4` (also sent to the Claude app).
At 4M (`ppo_3999984_steps`): 0.126 m/s, heading error 2.3°, cross-track 4.0 cm; arms pitch +1.37/−1.32, roll swing
0.5–0.6 rad, counter-swing correlation 0.38. Video `rl/walk_v7b_4M.mp4` (sent). walk_v7 stopped at ~9M to give v7b
the full CPU (v7 started falling more as commands widened; its best checkpoints are 6M/8M).

## Energy per metre (asked before bed) — `energy_report.py`
Mechanical power = Σ_joints |τ_j · q̇_j| (actuator torque × joint speed; braking counted too), integrated over time,
divided by distance walked. Cost of transport CoT = E / (m·g·d), m = 2.43 kg (dimensionless; lower = more efficient).

| policy @ 0.15 m/s cmd | speed | actuator power | energy / metre | CoT |
|---|---|---|---|---|
| walk_v7b @12M (arms) | 0.145 m/s | 25.1 W | 173 J/m | 7.3 |
| walk_v7 @6M (no arm swing) | 0.131 m/s | 22.7 W | 174 J/m | 7.3 |
| standing (both) | 0 | 0.01–0.2 W | — | — |

Breakdown for walk_v7b @12M: of the 25.1 W, **21.2 W goes into the joint damping** (the 0.64 N·m·s/rad back-EMF
model, dissipating 0.64·q̇² per joint) and 1.0 W into gear friction; only **~2.8 W is work delivered to the body →
~20 J/m, CoT ≈ 0.8** (in the range of small hobby humanoids; humans ≈ 0.05–0.1 mechanical). So the 173 J/m figure is
best read as a rough *motor-loss-included* estimate, and it scales directly with the damping guess (0.64 is an
estimate, not measured). Real electrical draw will differ: servos also burn current just holding torque.

Biggest consumers: arm joints (right arm-roll 2.9 W, arm-pitch 2.2 W, elbow 1.8 W) then knees (~1.8 W each).
Arm pitch and elbow move ~1.1–1.5 rad/s although only arm-roll is meant to swing → the policy fidgets the arms.
A per-joint energy penalty on the arms (or a lower arm action scale) would likely cut energy without losing the swing.

## Servo torque per joint (walk_v7b @14M, 0.15 m/s, 27 s; limit 3.0 Nm)
| joint | mean \|τ\| Nm | rms | 99th pct | standing mean |
|---|---|---|---|---|
| right-arm-roll | 1.48 | 1.53 | 1.80 | 0.00 |
| right-knee | 1.20 | 1.35 | 2.32 | 0.09 |
| left-arm-roll | 1.15 | 1.29 | 1.70 | 0.02 |
| left-arm-pitch | 1.14 | 1.28 | 1.71 | 0.02 |
| right-arm-pitch | 1.09 | 1.25 | 1.79 | 0.00 |
| right-arm-elbow | 1.06 | 1.18 | 1.69 | 0.00 |
| right-hip-yaw | 1.03 | 1.27 | 2.17 | 0.29 |
| left-knee | 1.03 | 1.22 | 2.29 | 0.19 |
| right-hip-pitch | 1.03 | 1.14 | 1.70 | 0.09 |
| left-hip-pitch | 1.03 | 1.15 | 1.88 | 0.16 |
| left-arm-elbow | 1.00 | 1.18 | 1.74 | 0.00 |
| left-hip-yaw | 0.79 | 0.96 | 2.31 | 0.30 |
| right-ankle-pitch | 0.79 | 0.99 | 1.72 | 0.21 |
| right-ankle-roll | 0.74 | 0.93 | 1.67 | 0.26 |
| left-ankle-roll | 0.61 | 0.80 | 1.68 | 0.25 |
| left-ankle-pitch | 0.60 | 0.80 | 1.70 | 0.04 |
| right-hip-roll | 0.60 | 0.83 | 1.70 | 0.02 |
| left-hip-roll | 0.48 | 0.59 | 1.33 | 0.02 |
| **all 18** | **0.94** | 1.12 | | |

No servo ever exceeds 2.9 Nm (0 % of the time) → ~25 % headroom even at the 99th percentile (peak 2.3 Nm, knees and
hip-yaw). Arms are surprisingly high (~1.0–1.5 Nm): hanging arms need almost no gravity torque, so this is mostly the
servos fighting the joint damping while the arms move fast (arm-roll ~1.9 rad/s × 0.64 ≈ 1.2 Nm) — same arm fidgeting
seen in the energy breakdown. Hip-yaw ~0.8–1.0 Nm is also more than a straight walk should need (policy twisting
the legs to steer). Both are candidates for a per-joint torque/energy penalty in a follow-up run.

### walk_v7c (01:31): v7b + anti-fidget energy penalty
v7b plateaued from 14M (best) to 18M and was stopped (checkpoints kept; 12-env names, e.g. `ppo_13999944_steps`).
v7c adds `--joint-energy-w 0.1`: penalty 0.1 × Σ_{arm joints + hip-yaw} |τ·q̇| (W). v7b spent ~12–13 W there
(arms fidgeting in pitch/elbow, hip-yaw twisting), so this costs ~1.3/step out of ~15 — enough to discourage useless
motion while the reference arm swing (arm-roll) stays cheap. Goal: same gait, lower energy/torque.
v7c @6M vs v7b @6M (0.15 m/s): total actuator power **15.9 W vs 23.3 W (127 vs 172 J/m, −26 %)**; arms + hip-yaw
4.1 W vs 10.1 W; mean |τ| arms 0.49 vs 0.91 Nm, legs 0.78 vs 0.82 Nm; speed 0.125 vs 0.136 m/s. Gait at 6M:
9.9 cm stride, 21 mm clearance, 100 % alternation, 80 % single support, 0 falls.

- 01:51 v7c stopped (plateau; 12M best), walk_v7d launched (penalty without arm-roll).
- 02:40 walk_v7d finished all 30M steps; evaluated (table in the summary). No training is running; the 03:00 kill
  switch has nothing left to stop.
