"""Train a velocity-command walking policy with Stable-Baselines3 PPO.

    python walk_env.py descriptor2.xml                 # check forward-axis detection first
    python train_walk.py --xml descriptor2.xml --envs 16 --steps 40000000
    tensorboard --logdir runs
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from humanoid_env import DEFAULT_XML
from walk_env import WalkEnv


def make_env(rank, seed, env_kwargs):
    def _init():
        env = Monitor(WalkEnv(**env_kwargs))
        env.reset(seed=seed + rank)
        return env
    return _init


class WalkCurriculum(BaseCallback):
    """Command magnitude ramps 0.3 -> 1.0 over the first 40% of training.
    Pushes are off for the first 30%, then ramp to full strength by 60%."""

    def __init__(self, total_steps, cmd_start=0.3):
        super().__init__()
        self.total, self.cmd_start = total_steps, cmd_start

    def _on_step(self):
        if self.n_calls % 50 == 0:
            frac = self.num_timesteps / self.total
            cmd = self.cmd_start + (1.0 - self.cmd_start) * min(1.0, frac / 0.4)
            push = min(1.0, max(0.0, (frac - 0.3) / 0.3))
            self.training_env.env_method("set_cmd_scale", cmd)
            self.training_env.env_method("set_push_scale", push)
            self.logger.record("curriculum/cmd_scale", cmd)
            self.logger.record("curriculum/push_scale", push)
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xml", default=DEFAULT_XML)
    p.add_argument("--envs", type=int, default=max(1, min(16, (os.cpu_count() or 8) - 2)))
    p.add_argument("--steps", type=int, default=40_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default="walk-" + time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--forward", default=None, choices=["+x", "-x", "+y", "-y"],
                   help="robot forward axis in the MJCF frame (default: auto-detect)")
    p.add_argument("--max-vx", type=float, default=0.25)
    p.add_argument("--min-vx", type=float, default=-0.05, help="negative = backward walking, e.g. -0.25")
    p.add_argument("--max-vy", type=float, default=0.08)
    p.add_argument("--max-yaw", type=float, default=0.5, help="turn rate limit rad/s, e.g. 0.8")
    p.add_argument("--gait-period", type=float, default=0.7)
    p.add_argument("--swing-height", type=float, default=0.02)
    p.add_argument("--max-push-bw", type=float, default=0.1, help="push strength while walking (x body weight)")
    p.add_argument("--action-filter", type=float, default=0.6, help="EMA on actions, 1 = off")
    p.add_argument("--action-rate-w", type=float, default=1.0)
    p.add_argument("--action-accel-w", type=float, default=0.5)
    p.add_argument("--lock-arms", action="store_true", help="penalise arm motion (default: arms are free to help)")
    p.add_argument("--servo-speed", type=float, default=None, help="servo no-load speed rad/s -> torque-speed curve (e.g. 4.7)")
    p.add_argument("--self-collision", nargs="?", const=True, default=False,
                   help='flag alone = all robot geoms collide; "arms" = arms vs torso/legs only (+ floor)')
    p.add_argument("--arm-contact-w", type=float, default=0.0, help="penalty per arm<->body contact (with --self-collision arms)")
    # servo dynamics (descriptor2 has no joint damping/armature: undamped springs -> hops and jitter)
    p.add_argument("--joint-damping", type=float, default=0.0, help="N m s/rad per joint (STS3215 back-EMF ~0.64)")
    p.add_argument("--armature", type=float, default=0.0, help="reflected rotor inertia, kg m^2 (~0.01)")
    p.add_argument("--frictionloss", type=float, default=0.0, help="gear friction, N m (~0.05)")
    p.add_argument("--knee-min", type=float, default=None, help="lowest knee command, rad (0 = no backward knees)")
    # gait shaping
    p.add_argument("--stride-w", type=float, default=0.0, help="touchdown bonus for a real forward step (0 = off)")
    p.add_argument("--min-stride", type=float, default=0.05, help="m, smallest same-foot stride target")
    p.add_argument("--min-air", type=float, default=0.15, help="s, a step counts only if the foot was up this long")
    p.add_argument("--contact-w", type=float, default=1.0, help="weight of the gait-clock contact schedule reward")
    p.add_argument("--foot-down-h", type=float, default=None, help="m, foot is down if lowest point below this (e.g. 0.004)")
    p.add_argument("--slip-w", type=float, default=0.0, help="linear penalty per m/s of any foot within --near-h of the floor (anti-shuffle)")
    p.add_argument("--near-h", type=float, default=0.005)
    p.add_argument("--swing-w", type=float, default=1.5, help="weight of the swing-foot clearance reward")
    p.add_argument("--sway-w", type=float, default=0.0, help="weight-shift reward: COM sways over the planted foot")
    p.add_argument("--sway-amp", type=float, default=0.03, help="m, lateral COM sway amplitude")
    p.add_argument("--foot-track-w", type=float, default=0.0, help="dense swing-foot height tracking along the gait clock")
    p.add_argument("--vel-sigma", type=float, default=0.15, help="m/s, width of the velocity-tracking reward")
    p.add_argument("--cmd-start", type=float, default=0.3, help="command curriculum start (fraction of the ranges)")
    p.add_argument("--ref-roll", type=float, default=0.0, help="reference gait: hip/ankle roll sway amplitude, rad (0 = no reference)")
    p.add_argument("--ref-lift", type=float, default=0.0, help="reference gait: knee bend at mid-swing, rad")
    p.add_argument("--ref-stride", type=float, default=0.0, help="reference gait: thigh swing gain (1 = stride matches command)")
    p.add_argument("--ref-sway-lead", type=float, default=0.05, help="reference gait: phase lead of the sway")
    p.add_argument("--ref-arm-down", type=float, default=0.0, help="reference: lower arms from the T-pose to the sides, rad (~1.4)")
    p.add_argument("--ref-arm-swing", type=float, default=0.0, help="reference: arm counter-swing gain x opposite thigh angle (~1.5)")
    p.add_argument("--joint-energy-w", type=float, default=0.0, help="penalty per W of |tau*qd| on arm + hip-yaw joints (anti-fidget)")
    p.add_argument("--energy-skip-arm-roll", action="store_true", help="exclude arm-roll (the swing joint) from --joint-energy-w")
    p.add_argument("--stance-frac", type=float, default=0.6, help="fraction of the gait cycle each foot is down")
    p.add_argument("--stand-prob", type=float, default=0.15, help="fraction of 'stand still' commands")
    p.add_argument("--ref-turn", type=float, default=0.0, help="reference: foot-yaw sweep gain for turning (~1.5)")
    p.add_argument("--flight-w", type=float, default=2.0, help="penalty per step with both feet up (lower for running)")
    p.add_argument("--cmd-mix", default=None, help='JSON command-mode probabilities, e.g. {"fwd":.3,"back":.2,"spin":.2,"arc":.2,"stand":.1}')
    p.add_argument("--inplace-step-w", type=float, default=0.5, help="fraction of stride_w paid per clean step when vx command ~0")
    p.add_argument("--stance-w", type=float, default=0.0, help="reward for the rest-pose stance width while standing (see walk_env)")
    p.add_argument("--stance-sigma", type=float, default=0.03, help="m, kernel width of --stance-w")
    p.add_argument("--arm-track-w", type=float, default=0.0, help="reward for following the reference arm swing (arm-roll)")
    p.add_argument("--arm-track-pitch", action="store_true", help="--arm-track-w also covers arm-pitch (arms at the sides)")
    p.add_argument("--arm-track-sigma", type=float, default=0.15, help="rad, width of the arm tracking kernel")
    p.add_argument("--arm-track-stand", action="store_true", help="arm tracking also while standing still")
    p.add_argument("--push-min-frac", type=float, default=0.1, help="push magnitude ~ U(this, 1) x max-push-bw (raise to train stronger pushes)")
    p.add_argument("--ref-side", type=float, default=0.0, help="reference sideways leg sweep gain for vy commands (sidestep, ~1)")
    p.add_argument("--min-width", type=float, default=0.07, help="m, feet closer than this sideways are penalised")
    p.add_argument("--min-width-w", type=float, default=0.0, help="penalty per cm below --min-width (feet crossing)")
    p.add_argument("--init-model", default=None, help="fine-tune from this PPO zip (needs --init-stats)")
    p.add_argument("--init-stats", default=None, help="VecNormalize pkl matching --init-model")
    # exploration
    p.add_argument("--log-std-init", type=float, default=-1.0, help="initial log std of exploration noise (-2.0 = std 0.135)")
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=3e-4, help="initial learning rate (linear decay to 0)")
    args = p.parse_args()

    run = Path("runs") / args.run_name
    run.mkdir(parents=True, exist_ok=True)
    env_kwargs = dict(xml_path=str(Path(args.xml).resolve()), forward=args.forward,
                      vx_range=[args.min_vx, args.max_vx], vy_range=[-args.max_vy, args.max_vy],
                      yaw_range=[-args.max_yaw, args.max_yaw], gait_period=args.gait_period,
                      swing_height=args.swing_height, max_push_bw=args.max_push_bw,
                      self_collision=args.self_collision, cmd_scale=args.cmd_start, push_scale=0.0,
                      heading_in_obs=True,
                      action_filter=args.action_filter, action_rate_w=args.action_rate_w,
                      action_accel_w=args.action_accel_w, free_arms=not args.lock_arms,
                      servo_speed=args.servo_speed, joint_damping=args.joint_damping, armature=args.armature,
                      frictionloss=args.frictionloss, knee_min=args.knee_min, stride_w=args.stride_w,
                      min_stride=args.min_stride, min_air=args.min_air, contact_w=args.contact_w,
                      foot_down_h=args.foot_down_h, stance_frac=args.stance_frac, stand_prob=args.stand_prob,
                      slip_w=args.slip_w, near_h=args.near_h, swing_w=args.swing_w, sway_w=args.sway_w,
                      sway_amp=args.sway_amp, foot_track_w=args.foot_track_w, vel_sigma=args.vel_sigma,
                      ref_roll=args.ref_roll, ref_lift=args.ref_lift, ref_stride=args.ref_stride, ref_sway_lead=args.ref_sway_lead,
                      ref_arm_down=args.ref_arm_down, ref_arm_swing=args.ref_arm_swing, joint_energy_w=args.joint_energy_w,
                      energy_skip_arm_roll=args.energy_skip_arm_roll, ref_turn=args.ref_turn, flight_w=args.flight_w,
                      cmd_mix=json.loads(args.cmd_mix) if args.cmd_mix else None, inplace_step_w=args.inplace_step_w, arm_track_w=args.arm_track_w, arm_track_pitch=args.arm_track_pitch, arm_track_sigma=args.arm_track_sigma, arm_track_stand=args.arm_track_stand, stance_w=args.stance_w, stance_sigma=args.stance_sigma,
                      ref_side=args.ref_side, push_min_frac=args.push_min_frac, min_width=args.min_width, min_width_w=args.min_width_w,
                      arm_contact_w=args.arm_contact_w)
    (run / "config.json").write_text(json.dumps(env_kwargs, indent=2))
    (run / "train_args.json").write_text(json.dumps(vars(args), indent=2))       # PPO settings, for replay

    torch.set_num_threads(2)
    venv = SubprocVecEnv([make_env(i, args.seed, env_kwargs) for i in range(args.envs)])
    if args.init_stats:
        venv = VecNormalize.load(args.init_stats, venv)       # keep the parent's obs statistics (they keep adapting)
        venv.training, venv.norm_reward = True, True
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)

    n_steps = max(64, 8192 // args.envs)
    model = PPO(
        "MlpPolicy", venv,
        n_steps=n_steps,
        batch_size=min(2048, n_steps * args.envs),
        n_epochs=5,
        learning_rate=lambda progress: args.lr * progress,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=args.ent_coef, max_grad_norm=1.0,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]),
                           activation_fn=torch.nn.ELU, log_std_init=args.log_std_init),
        tensorboard_log=str(run / "tb"),
        device="cpu", seed=args.seed, verbose=1,
    )
    if args.init_model:
        # fine-tune: same network, fresh optimiser schedule; exploration std is reset to log_std_init
        parent = PPO.load(args.init_model, device="cpu")
        model.policy.load_state_dict(parent.policy.state_dict())
        with torch.no_grad():
            model.policy.log_std.fill_(args.log_std_init)
    callbacks = [
        WalkCurriculum(args.steps, args.cmd_start),
        CheckpointCallback(save_freq=max(1, 2_000_000 // args.envs), save_path=str(run / "ckpt"),
                           name_prefix="ppo", save_vecnormalize=True),
    ]
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks, progress_bar=True)
    except KeyboardInterrupt:
        print("Interrupted - saving what we have.")
    model.save(run / "final_model")
    venv.save(str(run / "vecnormalize.pkl"))
    print(f"Saved to {run}")


if __name__ == "__main__":
    main()
