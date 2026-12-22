"""Train the squat <-> stand skill (squat_env.py) with SB3 PPO. Same PPO settings as train_walk.py.

    python train_squat.py --envs 12 --steps 10000000 --run-name squat_v1
    python squat_report.py --run runs/squat_v1            # depth reached, tilt, feet, energy, falls (+ --video)
"""
import argparse, json, os, time
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from humanoid_env import DEFAULT_XML
from squat_env import SquatEnv


def make_env(rank, seed, kw):
    def _init():
        env = Monitor(SquatEnv(**kw)); env.reset(seed=seed + rank); return env
    return _init


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xml", default=DEFAULT_XML)
    p.add_argument("--envs", type=int, default=12)
    p.add_argument("--steps", type=int, default=10_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default="squat-" + time.strftime("%Y%m%d-%H%M%S"))
    # squat reference
    p.add_argument("--knee-max", type=float, default=1.45, help="rad, knee bend at full depth (MJCF limit 1.57)")
    p.add_argument("--ankle-share", type=float, default=0.5, help="fraction of the knee bend taken at the ankle (rest at the hip)")
    p.add_argument("--arm-fwd", type=float, default=1.0, help="rad, arms reach forward at full depth (counterweight)")
    p.add_argument("--move-s", type=float, default=1.6, help="s, duration of the min-jerk down/up movement")
    p.add_argument("--min-depth", type=float, default=0.4, help="shallowest commanded squat (fraction of full depth)")
    # reward weights
    p.add_argument("--pose-w", type=float, default=3.0); p.add_argument("--height-w", type=float, default=2.0)
    p.add_argument("--energy-w", type=float, default=0.02, help="penalty per W of total mechanical power")
    # servo model (see CLAUDE.md) + smoothing
    p.add_argument("--servo-speed", type=float, default=4.7); p.add_argument("--joint-damping", type=float, default=0.64)
    p.add_argument("--armature", type=float, default=0.01); p.add_argument("--frictionloss", type=float, default=0.05)
    p.add_argument("--knee-min", type=float, default=0.0)
    p.add_argument("--action-filter", type=float, default=0.6)
    p.add_argument("--action-rate-w", type=float, default=1.0); p.add_argument("--action-accel-w", type=float, default=0.5)
    p.add_argument("--log-std-init", type=float, default=-2.0); p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--init-model", default=None); p.add_argument("--init-stats", default=None)
    p.add_argument("--self-collision", default=None, help='"arms" = arms vs torso/legs (+ floor); default off')
    p.add_argument("--arm-contact-w", type=float, default=0.0, help="penalty per arm<->body contact")
    a = p.parse_args()

    run = Path("runs") / a.run_name; run.mkdir(parents=True, exist_ok=True)
    kw = dict(xml_path=str(Path(a.xml).resolve()), knee_max=a.knee_max, ankle_share=a.ankle_share, arm_fwd=a.arm_fwd,
              move_s=a.move_s, min_depth=a.min_depth, pose_w=a.pose_w, height_w=a.height_w, energy_w=a.energy_w,
              servo_speed=a.servo_speed, joint_damping=a.joint_damping, armature=a.armature, frictionloss=a.frictionloss,
              knee_min=a.knee_min, action_filter=a.action_filter, action_rate_w=a.action_rate_w,
              action_accel_w=a.action_accel_w, free_arms=True, foot_down_h=0.004)
    if a.self_collision:
        kw.update(self_collision=a.self_collision, arm_contact_w=a.arm_contact_w)
    (run / "config.json").write_text(json.dumps(kw, indent=2))
    (run / "train_args.json").write_text(json.dumps(vars(a), indent=2))

    torch.set_num_threads(2)
    venv = SubprocVecEnv([make_env(i, a.seed, kw) for i in range(a.envs)])
    if a.init_stats:
        venv = VecNormalize.load(a.init_stats, venv); venv.training = venv.norm_reward = True
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
    n_steps = max(64, 8192 // a.envs)
    model = PPO("MlpPolicy", venv, n_steps=n_steps, batch_size=min(2048, n_steps * a.envs), n_epochs=5,
                learning_rate=lambda prog: a.lr * prog, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                max_grad_norm=1.0, policy_kwargs=dict(net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]),
                                                      activation_fn=torch.nn.ELU, log_std_init=a.log_std_init),
                tensorboard_log=str(run / "tb"), device="cpu", seed=a.seed, verbose=1)
    if a.init_model:          # fine-tune: copy the parent's network, reset exploration noise
        model.policy.load_state_dict(PPO.load(a.init_model, device="cpu").policy.state_dict())
        with torch.no_grad():
            model.policy.log_std.fill_(a.log_std_init)
    ckpt = CheckpointCallback(save_freq=max(1, 2_000_000 // a.envs), save_path=str(run / "ckpt"), name_prefix="ppo",
                              save_vecnormalize=True)
    try:
        model.learn(total_timesteps=a.steps, callback=[ckpt], progress_bar=True)
    except KeyboardInterrupt:
        print("Interrupted - saving what we have.")
    model.save(run / "final_model"); venv.save(str(run / "vecnormalize.pkl")); print(f"Saved to {run}")


if __name__ == "__main__":
    main()
