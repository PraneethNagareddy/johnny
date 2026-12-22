# Johnny — 18-DOF humanoid RL (MuJoCo + Stable-Baselines3 PPO)

Hand-off from a chat session. Read this first. Johnny is a 350 mm, 2.43 kg humanoid (18 DOF, Feetech STS3215 12 V servos,
3 Nm force limit, ~4.7 rad/s no-load). Owner: Praneeth.

## Working conventions
- Software must be **extensible and replayable**: every run writes `runs/<name>/config.json`, checkpoints every 2M steps
  (`ckpt/ppo_<N>_steps.zip` + `ppo_vecnormalize_<N>_steps.pkl`), and eval loads the saved config.
- **Always explain reward functions** in code comments and in replies: what each term rewards/penalises and why.
- Keep scripts together in one folder (they import each other). A stale `humanoid_env.py` next to a newer `walk_env.py`
  caused an `action_filter` AttributeError before.
- Environment: Mac Studio, Python 3.12.10, venv. `pip install mujoco gymnasium numpy "stable-baselines3[extra]" tensorboard imageio imageio-ffmpeg`.
  Live viewer needs `mjpython`. PPO runs on CPU (small MLP).
- MJCF (electronics, from 2026-11-17): `/Users/nagareddy/urdf/with-electronics/johnny_with_electronics/johnny_e1.xml`, built from the CAD export by `build_sim_model.py` (2.062 kg).
- Old MJCF: `/Users/nagareddy/CLionProjects/johnny-sim/descriptor2-com-adjusted/descriptor2.xml` (meshes live beside it; kp = 17 in the file, no joint damping/armature — see get-up notes).
- Notes: base frame sits at the CAD origin, not the COM or world origin; forward axis auto-detects as −y.
  Self-collision is off for push/walk/jump (speed), **on** for get-up.

## Layout (cleaned up 17 Nov 2026)
Run everything from `rl/` with `../.mjvenv/bin/python` (the `mjenv` venv lacks tensorboard).
| folder | contents |
|---|---|
| `rl/` | envs (`humanoid_env`, `walk_env`, `squat_env`, `oneleg_env`, `getup_env` (base for getup2), `getup2_env`), trainers (`train_walk`, `train_squat`, `train_oneleg`, `train_getup2`, `launch_e1.py`), reports (`gait_report`, `motion_report`, `energy_report`, `squat_report`, `oneleg_report`, `getup2_report`, `collision_audit`, `check_registry`), `showreel_skills.py`, `evals/` (push / sidestep / foot-gap / leg-contact checks + result txts), reports (`E1_NIGHT_REPORT.md`, `SIM2REAL_POLICIES.md` = **registry of the best policy per skill**, `WALK_NIGHT_REPORT.md`) |
| `rl/runs/` | only the kept policies: current robot `omni_e1t`, `run_e1b`, `squat_e1`, `oneleg_e1`, `getup3_e1`; old-model ★ `walk_v7b` (14M ckpt), `omni_v4`, `run_v2`, `squat_v1`, `oneleg_v4`, `getup2_v1`. Each has config.json, train_args.json, train.log, tb/ |
| `rl/videos_e1/` | `showreel_10_skills.mp4` only |
| `stance/` | keyframe ("stance") discovery by CEM: `getup_script.py` (symmetric get-up), `rollover_search.py`, `sit_script.py`, `lunge_script.py` (asymmetric kneel→half-kneel→stand, sit→stand), `scoot_script.py` (seated scoot back/forward for docking); `stance/keyframes/*.json` = the scripts the policies use. Run from `rl/`: `JOHNNY_XML=<xml> ../.mjvenv/bin/python ../stance/lunge_script.py --play ../stance/keyframes/kneel_to_stand_e1.json` |
| `mjcf_scripts/` | `build_sim_model.py` (CAD export → sim-ready johnny_e1.xml), `print_mass_variant.py` (lighter printed parts), `add_electronics.py` + `electronics.json` (old descriptor3), `getup_morph_models.py`, `check_com.py` |

Deleted in the cleanup: all intermediate/superseded runs and checkpoints, old videos, the RL-from-scratch get-up (`train_skill`/`eval_skill`), jump, push_v1 trainer, old root folders (push-resistant/, walk/, stand/).
Section "State of experiments" below is history; many runs it names no longer exist.

## State of experiments
- **Push recovery** `runs/push_v1`: survival 100% @2.4 N, 50% @7.2 N, 25% @9.5 N, 0% ≥14 N (fixed-force sweep).
- **Walking** `runs/walk_v6` (running, current focus): goal = human-like gait, slow is fine, measurable strides, no hops.
  walk_v5 baseline @0.15 m/s (`gait_report.py`): double support 86%, clearance 6.5 mm, L/R alternation 52% → it shuffles.
  v6 = servo damping/armature/friction + knee ≥ 0 + std 0.135, foot-down = lowest point < 4 mm, and a new touchdown
  **stride reward** (`stride_w` 8: clip(forward step / max(min_stride, |vx|·period), 0, 1), only if the foot was up ≥ 0.15 s),
  contact schedule weight 2, period 0.8 s, stance 0.6, vx 0–0.2, vy ±0.03, yaw ±0.2, no pushes:
    ```
    python train_walk.py --xml <xml> --envs 16 --steps 30000000 --run-name walk_v6 --servo-speed 4.7 \
      --joint-damping 0.64 --armature 0.01 --frictionloss 0.05 --knee-min 0 --min-vx 0 --max-vx 0.2 --max-vy 0.03 --max-yaw 0.2 \
      --max-push-bw 0 --stand-prob 0.1 --gait-period 0.8 --stance-frac 0.6 --swing-height 0.02 --stride-w 8 --min-stride 0.05 \
      --min-air 0.15 --contact-w 2 --foot-down-h 0.004 --log-std-init -2.0 --ent-coef 0
    ```
  Result: stood still for 2M, then at 4M **reward-hacked by shuffling**: 0.15 m/s with ZERO counted steps, feet lifted
  1–2 mm, knees straight (0.01–0.05 rad), feet sliding ~0.1 m/s (velocity reward paid, old slip penalty too weak).
  **`walk_v6b`** (running): + `--slip-w 10` (linear penalty per m/s of any foot within `--near-h` 5 mm of the floor)
  + `--swing-w 3` + `--log-std-init -1.8`. Re-scored: the v6 shuffle now earns 3.4/step vs 6.2 standing still.
  Result: stood still at 2M (0 steps) — anti-shuffle worked, but standing is now the local optimum (lifting a foot needs
  a lateral weight shift that noise rarely finds; cmd curriculum at 0.3 → vx ≤ 0.06 makes standing nearly free).
  **`walk_v6c`** (running): + `--sway-w 2 --sway-amp 0.03` (COM lateral offset from feet midpoint tracks
  sway_amp·sin(2π(phase−0.05)), σ 1.5 cm), `--foot-track-w 2` (swing-foot lowest point tracks swing_height·sin(π s),
  planted foot 0, σ 1 cm), `--vel-sigma 0.08` (was 0.15), `--cmd-start 0.6`. Standing still now 7.0/step vs ~15 for walking.
  Note: jobs started with `&` from a non-interactive shell ignore SIGINT — stop them with SIGTERM (checkpoints are kept).
  Judge with `python gait_report.py --run runs/walk_v6 --model ... --stats ... --vx 0.15` (stride, steps/s, clearance,
  alternation, flight/double/single support), not ep_rew_mean.
- **WALKING WORKS: `walk_v7` / `walk_v7b`** (29 Oct). RL alone (v6, v6b, v6c) never found stepping: shuffled or
  stood still. What worked: a clock-driven **reference gait + learned residual** (`--ref-roll 0.25 --ref-lift 0.5
  --ref-stride 0.5 --ref-sway-lead 0`, period 0.8 s): hip roll +ρ / ankle roll −ρ on both legs shifts the weight onto
  the stance foot (found by hand), swing knee lift, thigh sweep scaled with c_vx, ankle keeps the foot level.
  walk_v7 @2–8M at 0.15 m/s: 10 cm regular strides, 16–25 mm clearance, 100 % alternation, ~78 % single support, 0 falls.
  **walk_v7b = v7 + arms**: MJCF rest pose is a T-pose; `--ref-arm-down 1.4` hangs the arms (left pitch +, right −),
  `--ref-arm-swing 1.5` counter-swings them via arm-roll (negative roll = hand forward). The owner called v7b "the most
  human-like I've ever seen". Full details, reward formulas and commands: `rl/WALK_NIGHT_REPORT.md`.
  12-env runs name checkpoints `ppo_1999992_steps` etc.
  Best checkpoints: **walk_v7b `ppo_13999944_steps` (14M)** = most human-like, calmest standing, 184 J/m;
  **walk_v7d `final_model.zip` (30M)** = `--joint-energy-w 0.1 --energy-skip-arm-roll` (power penalty on arm pitch/
  elbow + hip-yaw, swing joint exempt): same gait, 130 J/m (−30 %), but jitterier standing. walk_v7c penalised
  arm-roll too and lost the arm swing. Tools: `gait_report.py`, `energy_report.py`.
- **Backward / turning / spin / fast walk (29 Oct morning)** — all fine-tuned from walk_v7b @14M (`--init-model/--init-stats`).
  Registry with deploy files and numbers: **`rl/SIM2REAL_POLICIES.md`**; launch commands: `launch_v8.sh`.
  **`omni_v4`** = best one-policy fwd/back/spin/arcs/stand, arms at the sides, 117–122 J/m; **`squat_v1`** (squat_env.py,
  train_squat.py, squat_report.py) = squat to commanded depth and stand up; `run_v2` = fast walk 0.36 m/s,
  21.6 cm strides (no flight phase). New env options: `ref_turn`, `cmd_mix`, `inplace_step_w`, `flight_w`, `arm_track_*`.
  **MJCF naming gotcha:** `<side>-hip-yaw` rotates about the forward axis (really roll) and `<side>-hip-roll` about the
  vertical axis (really yaw); the turning reference drives `hip-roll`. Arm swing saturates at ~0.6 rad p-p (servo speed).
  **`oneleg_v4`** (oneleg_env.py / train_oneleg.py / oneleg_report.py) = stand on either leg on command, survives 0.15 BW pushes.
  Walk/run/squat/one-leg train with self-collision OFF by default: oneleg_v1 pushed an elbow 28 mm into the battery
  (v3 = self-collision on + arm-contact penalty; v3 still RESTED the lifted foot on the stance ankle — the
  reference leaned the free leg inward. v4: free leg straightens + 0.1 rad outward, contact penalty; truly in the air). Audit any policy with `collision_audit.py`.
  Tools: `motion_report.py` (per-command metrics), `showreel.py` (scripted command sequence video / live view).
- **Walking (old)** `runs/walk_v5`: forward tracks well (0.185 achieved @0.2 cmd, heading err ~1°); **backward is weak** (≈1/3 of commanded speed, large sideways drift). Ideas: bias command sampling toward backward, penalise lateral velocity.
- **Jump**: failed; run `jump_probe.py` first to see whether the servos can physically do 2 cm.
- **GET-UP FROM THE FLOOR WORKS (29 Oct, fresh approach)**: scripted keyframes found by CEM search in sim
  (`getup_script.py` prone, `rollover_search.py` supine→roll→prone), then residual RL `getup2_env.py`/`train_getup2.py`
  (`getup2_v1`), eval `getup2_report.py`. Single attempt ~94 % (scripts alone the same — RL residual adds little);
  **with up to 2 retries (re-detect face-up/down, restart the script) 200/200 in sim**, 4.7 s face-down / 8.6 s face-up; side starts 120/120 (all four start types, `--side-p`). Key facts: arms too short for hand support
  in a balanced bent stance → arms THROW the COM over the feet; CEM needs progress shaping + a milestone bonus + a sigma
  floor or it collapses onto a plateau; first roll-over search twisted the legs 180° about the vertical hip axis (limited now).
  Details + reward: `rl/SIM2REAL_POLICIES.md`. The notes below are the older RL-from-scratch attempts.
- **Get-up** (current focus):
  - `getup_v1` (old light-penalty reward) did stand up (odd wide, leaning stance, arms raised).
  - `getup_hands2` (fresh, heavy penalties from step 0, lr 1e-4): 0% success, 0% kneeling after 8M → killed (calm local optimum).
  - `getup_v3` (penalty ramp + `--ent-coef 0.005`): reaches **kneeling in 100% of episodes by 2M, 0% standing at 2M and 4M**; hand use 25%→0%. Render: folded low kneel, torso upright, arms raised.
  - `getup_v3b` (first squat bonus, loose definition) was **reward-hacked**: eval said 55% squat but the render showed a crumpled heap on the floor (hips/shins down). Squat check is now strict (see above). Restart from the `getup_v3` checkpoint (not v3b) as `getup_v3c`:
    ```
    python train_skill.py --task getup --xml <xml> --envs 16 --steps 30000000 --servo-speed 4.7 --ent-coef 0.005 \
      --kneel-bonus 0.5 --squat-bonus 2.0 --pen-start 0.5 \
      --resume runs/getup_v3 --resume-model runs/getup_v3/ckpt/ppo_6000000_steps.zip \
      --resume-stats runs/getup_v3/ckpt/ppo_vecnormalize_6000000_steps.pkl --lr 2e-4 --run-name getup_v3c
    ```
  - `getup_v3c` (strict squat, from v3 6M): flat ep_rew_mean ≈1.12k for 4M → stopped. Diagnosis at 2M: kneels 100%, squat 0%;
    sits on knees + hip joints with soles facing UP (foot-flat dot −0.94), feet ~10 cm off the COM; sparse squat bonus never fired.
  - **`getup_v4`** (running): kneel/hand bonus 0, squat 1.0, feet_under 1.0, 30% crouched starts, from v3 6M:
    ```
    python train_skill.py --task getup --xml <xml> --envs 16 --steps 30000000 --servo-speed 4.7 --ent-coef 0.005 \
      --kneel-bonus 0 --hand-bonus 0 --squat-bonus 1.0 --feet-under-w 1.0 --crouch-start-p 0.3 --pen-start 0.5 \
      --resume runs/getup_v3 --resume-model runs/getup_v3/ckpt/ppo_6000000_steps.zip \
      --resume-stats runs/getup_v3/ckpt/ppo_vecnormalize_6000000_steps.pkl --lr 2e-4 --run-name getup_v4
    ```
    Training ep_rew_mean includes crouched starts (inflated); judge progress with `eval_skill.py` (lying starts only).
    Result: stopped at 4M — still kneels 100% from lying AND 0/10 stand from crouched starts (falls from the crouch into
    the old kneel; feet_under ≈0). The v3 kneeling prior blocks learning → do not resume from v3 for this reward.
  - **`getup_v4b`** (running): same v4 reward, trained FROM SCRATCH, `--pen-start 0.1 --lr 3e-4` (no --resume).
    First sign of life to look for: standing from crouched starts, before anything changes from lying.
    Result: stopped at 6M — kneel 67% from lying, 0/10 stand from crouched starts (it rises, then deliberately sits).
  - **Root cause of the whole kneel plateau (found in v4b):** exploration noise. Open-loop stand-up from a crouch: 12/20
    stand with no noise, 0/20 at action-noise std 0.1, return −211 at std 0.4 (v4b's std, kept up by ent_coef 0.005) vs ~850
    for sitting — so sitting is the rational choice while exploring (likely also why getup_v1's stance is wide/leaning).
    Also: with any noise Johnny hops by fractions of a mm and both feet lose contact on 20–70% of steps, so the old
    contact-based `standing` check flickered off; it now uses foot height (< 4 mm, `_geom_bottom`).
  - **`getup_v4c`** (running): v4b + `--ent-coef 0 --log-std-init -1.6` (std 0.2, new flag) + the foot-height standing check.
    If it still sits: try correlated noise (gSDE, `use_sde=True`) or a stronger `--action-filter`.
    Result: stopped at 8M — calm (energy ~21 J vs ~100 J in v4b) and kneels 100% from lying, but 0/10 stand from crouched
    starts; it rises, hops, then sits with **backward-bent knees** (knee −0.3..−0.5 rad; MJCF knee range is ±90°).
    `diag_crouch_only` (100% crouched starts, 6 envs) stayed ≈600 for 1.6M → not a curriculum problem.
  - **Second root cause: undamped joints.** descriptor2 has kp **17** (not 40), dof damping 0, armature 0, frictionloss 0
    (the `damping="0.1"` on `<position>` is not applied). Leg joints are undamped springs at 5–37 Hz (damping ratio 0.000),
    so small target noise makes Johnny ring, hop and topple. Fix (env options, XML untouched): `--joint-damping 0.64`
    (STS3215 back-EMF ≈ stall/no-load = 3/4.7), `--armature 0.01`, `--frictionloss 0.05` — estimates until measured on a real
    servo. Open-loop crouch→stand: 12/20 → 24/30; under noise std 0.1 return 398 → 1.8k. `--knee-min 0` forbids backward knees.
  - **`getup_v5`** (running): v4c + those servo dynamics + `--knee-min 0` + `--log-std-init -2.0` (std 0.135):
    ```
    python train_skill.py --task getup --xml <xml> --envs 16 --steps 30000000 --servo-speed 4.7 --ent-coef 0 --log-std-init -2.0 \
      --joint-damping 0.64 --armature 0.01 --frictionloss 0.05 --knee-min 0 \
      --kneel-bonus 0 --hand-bonus 0 --squat-bonus 1.0 --feet-under-w 1.0 --crouch-start-p 0.3 --pen-start 0.1 --lr 3e-4 --run-name getup_v5
    ```
    Result (stopped at 6.7M, paused by the user to work on walking): from 'crouched' starts stands 9/10, return ~4.4k,
    no jitter (lean ~2°, peak joint speed 2.7 rad/s); from lying it lies still (kneel 0%).
    CAVEAT found by the user: the crouched starts are mostly near-standing (median COM 0.88·h0, 87% already count as
    `standing` at t=0; knee command limit 90° allows a balanced flat-foot crouch only down to ~0.75·h0).
    Next for get-up: real kneel / half-kneel / low-lunge start poses, standing threshold ~0.9·h0, resume from v5 6M.
    Open question for the owner: is the real knee limited to 90° (MJCF) or does it bend further?
  - Servo dynamics + `_geom_bottom` now live in `humanoid_env.py` (all tasks); getup passes them through **kw.
  - Hypothesis (unverified): the kneel→squat→stand transition needs real knee/hip torque; if squat stays at 0% look at the servo-speed limit and rise-speed penalty.
  - Fallback: resume from `runs/getup_v1` with the same new flags.
  - Goals: smooth, energy-efficient, human-like; hands may be used for support; speed is **not** rewarded (3–4 s is fine).

## Open issues / ideas
- Jitter after standing was reported; check `eval_skill.py` jitter/lean numbers once a policy stands.
- Peak joint speeds in eval are 8–13 rad/s (> servo 4.7): the torque–speed curve limits torque, not speed; consider a hard rate limit.
- Real-hardware gap: kp is a guess (40); identify kp/armature/friction/latency on a real STS3215 and randomise in training.
- Push policy yaw drift after pushes (no heading in obs); walk env already has heading error in obs.
- Earlier chat sessions could not run anything; Claude Code sessions can (MuJoCo 3.15 + SB3 2.9 in `../.mjvenv`), and launched v3c/v4.