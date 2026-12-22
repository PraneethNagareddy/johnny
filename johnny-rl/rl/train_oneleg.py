"""Train standing / balancing on one leg (oneleg_env.py: reference weight shift + lift, learned residual) with SB3 PPO.

    python train_oneleg.py --envs 16 --steps 10000000 --run-name oneleg_v1
    python oneleg_report.py --run runs/oneleg_v1          # hold time, clearance, sway, tilt, energy, falls (+ --video)
"""
import argparse, json, os, time
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from humanoid_env import DEFAULT_XML
from oneleg_env import OneLegEnv


def make_env(rank, seed, kw):
    def _init():
        env = Monitor(OneLegEnv(**kw)); env.reset(seed=seed + rank); return env
    return _init


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xml", default=DEFAULT_XML)
    p.add_argument("--envs", type=int, default=12)
    p.add_argument("--steps", type=int, default=10_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default="oneleg-" + time.strftime("%Y%m%d-%H%M%S"))
    # one-leg reference + reward weights (see oneleg_env.py)
    p.add_argument("--lean", type=float, default=0.3, help="rad, ankle roll / true hip roll weight shift")
    p.add_argument("--lift-knee", type=float, default=1.0, help="rad, knee bend of the free leg")
    p.add_argument("--shift-s", type=float, default=1.2); p.add_argument("--lift-s", type=float, default=0.8)
    p.add_argument("--pose-w", type=float, default=2.0); p.add_argument("--bal-w", type=float, default=2.0)
    p.add_argument("--energy-w", type=float, default=0.02, help="penalty per W of total mechanical power")
    p.add_argument("--arm-w", type=float, default=0.0, help="reward for arms hanging at the sides")
    p.add_argument("--arm-contact-w", type=float, default=0.0, help="penalty per arm<->body contact (needs --self-collision)")
    p.add_argument("--free-abd", type=float, default=None, help="rad: lifted leg straightens and swings this far OUTWARD (v4: 0.1)")
    p.add_argument("--free-contact-w", type=float, default=0.0, help="penalty per contact of the lifted leg with the other leg/floor")
    p.add_argument("--self-collision", action="store_true", help="robot<->robot contacts on (arms cannot pass through the body)")
    p.add_argument("--init-model", default=None); p.add_argument("--init-stats", default=None)
    p.add_argument("--max-push-bw", type=float, default=0.0, help="random pushes (x body weight) to train recovery")
    # servo model (see CLAUDE.md) + smoothing
    p.add_argument("--servo-speed", type=float, default=4.7); p.add_argument("--joint-damping", type=float, default=0.64)
    p.add_argument("--armature", type=float, default=0.01); p.add_argument("--frictionloss", type=float, default=0.05)
    p.add_argument("--knee-min", type=float, default=0.0)
    p.add_argument("--action-filter", type=float, default=0.6)
    p.add_argument("--action-rate-w", type=float, default=1.0); p.add_argument("--action-accel-w", type=float, default=0.5)
    p.add_argument("--log-std-init", type=float, default=-2.0); p.add_argument("--lr", type=float, default=3e-4)
    a = p.parse_args()

    run = Path("runs") / a.run_name; run.mkdir(parents=True, exist_ok=True)
    kw = dict(xml_path=str(Path(a.xml).resolve()), lean=a.lean, lift_knee=a.lift_knee, shift_s=a.shift_s, lift_s=a.lift_s,
              pose_w=a.pose_w, bal_w=a.bal_w, energy_w=a.energy_w, max_push_bw=a.max_push_bw, self_collision=a.self_collision, arm_w=a.arm_w, arm_contact_w=a.arm_contact_w, free_abd=a.free_abd, free_contact_w=a.free_contact_w,
              servo_speed=a.servo_speed, joint_damping=a.joint_damping, armature=a.armature, frictionloss=a.frictionloss,
              knee_min=a.knee_min, action_filter=a.action_filter, action_rate_w=a.action_rate_w,
              action_accel_w=a.action_accel_w, free_arms=True, foot_down_h=0.004)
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
