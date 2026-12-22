"""Train the residual get-up (getup2_env.py: scripted keyframe reference + learned correction) with SB3 PPO.

    python train_getup2.py --envs 16 --steps 15000000 --run-name getup2_v1
    python getup2_report.py --run runs/getup2_v1          # success rate per start, time, smoothness, energy (+ --video)
"""
import argparse, json, os, time
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from humanoid_env import DEFAULT_XML
from getup2_env import GetUp2Env


def make_env(rank, seed, kw):
    def _init():
        env = Monitor(GetUp2Env(**kw)); env.reset(seed=seed + rank); return env
    return _init


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xml", default=DEFAULT_XML)
    p.add_argument("--envs", type=int, default=12)
    p.add_argument("--steps", type=int, default=10_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default="getup2-" + time.strftime("%Y%m%d-%H%M%S"))
    # reference scripts + reward weights (see getup2_env.py)
    p.add_argument("--prone-script", default="/Users/nagareddy/PycharmProjects/johnny-rl/stance/keyframes/getup_script_prone_t22.json")
    p.add_argument("--rollover-script", default="/Users/nagareddy/PycharmProjects/johnny-rl/stance/keyframes/getup_script_rollover.json")
    p.add_argument("--supine-p", type=float, default=0.5, help="fraction of face-up starts")
    p.add_argument("--pose-w", type=float, default=2.0); p.add_argument("--rise-w", type=float, default=1.0)
    p.add_argument("--stand-w", type=float, default=3.0); p.add_argument("--energy-w", type=float, default=0.01)
    p.add_argument("--res-scale", type=float, default=0.3); p.add_argument("--res-scale-arm", type=float, default=0.5)
    p.add_argument("--script-kind", default="sym", choices=("sym", "lunge"), help="keyframe format of --prone-script")
    p.add_argument("--servo-rand", type=float, default=0.0, help="per-episode +-fraction on kp/damping/armature/friction/torque")
    p.add_argument("--retries", type=int, default=0, help="re-roll / re-run the script when not standing (also during training)")
    # servo model (see CLAUDE.md) + smoothing
    p.add_argument("--servo-speed", type=float, default=4.7); p.add_argument("--joint-damping", type=float, default=0.64)
    p.add_argument("--armature", type=float, default=0.01); p.add_argument("--frictionloss", type=float, default=0.05)
    p.add_argument("--knee-min", type=float, default=0.0)
    p.add_argument("--action-filter", type=float, default=0.6)
    p.add_argument("--action-rate-w", type=float, default=1.0); p.add_argument("--action-accel-w", type=float, default=0.5)
    p.add_argument("--log-std-init", type=float, default=-2.0); p.add_argument("--lr", type=float, default=3e-4)
    a = p.parse_args()

    run = Path("runs") / a.run_name; run.mkdir(parents=True, exist_ok=True)
    kw = dict(xml_path=str(Path(a.xml).resolve()), prone_script=str(Path(a.prone_script).resolve()),
              rollover_script=str(Path(a.rollover_script).resolve()), supine_p=a.supine_p, pose_w=a.pose_w,
              rise_w=a.rise_w, stand_w=a.stand_w, energy_w=a.energy_w, res_scale=a.res_scale, res_scale_arm=a.res_scale_arm,
              servo_speed=a.servo_speed, joint_damping=a.joint_damping, armature=a.armature, frictionloss=a.frictionloss,
              knee_min=a.knee_min, action_filter=a.action_filter, action_rate_w=a.action_rate_w,
              action_accel_w=a.action_accel_w, script_kind=a.script_kind, servo_rand=a.servo_rand, retries=a.retries)
    (run / "config.json").write_text(json.dumps(kw, indent=2))
    (run / "train_args.json").write_text(json.dumps(vars(a), indent=2))

    torch.set_num_threads(2)
    venv = VecNormalize(SubprocVecEnv([make_env(i, a.seed, kw) for i in range(a.envs)]),
                        norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
    n_steps = max(64, 8192 // a.envs)
    model = PPO("MlpPolicy", venv, n_steps=n_steps, batch_size=min(2048, n_steps * a.envs), n_epochs=5,
                learning_rate=lambda prog: a.lr * prog, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                max_grad_norm=1.0, policy_kwargs=dict(net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]),
                                                      activation_fn=torch.nn.ELU, log_std_init=a.log_std_init),
                tensorboard_log=str(run / "tb"), device="cpu", seed=a.seed, verbose=1)
    ckpt = CheckpointCallback(save_freq=max(1, 2_000_000 // a.envs), save_path=str(run / "ckpt"), name_prefix="ppo",
                              save_vecnormalize=True)
    try:
        model.learn(total_timesteps=a.steps, callback=[ckpt], progress_bar=True)
    except KeyboardInterrupt:
        print("Interrupted - saving what we have.")
    model.save(run / "final_model"); venv.save(str(run / "vecnormalize.pkl")); print(f"Saved to {run}")


if __name__ == "__main__":
    main()
