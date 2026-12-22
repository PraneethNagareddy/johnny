"""Energy per metre of walking (run from rl/):
    python energy_report.py --run runs/walk_v7b --model runs/walk_v7b/ckpt/ppo_11999976_steps.zip \
        --stats runs/walk_v7b/ckpt/ppo_vecnormalize_11999976_steps.pkl --vx 0.15

Mechanical energy = time integral of sum over joints of |tau_j * qdot_j| (actuator torque x joint speed, positive
and negative work both counted - a servo spends energy braking too). Cost of transport CoT = E / (m g d).
This is MECHANICAL output; electrical input is higher (STS3215 efficiency is roughly 20-40 %, and the servos also
draw current just to hold torque, which mechanical work does not see - see the 'holding' line).
"""
import argparse
import json
import sys

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, ".")
from walk_env import WalkEnv  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run"); p.add_argument("--model"); p.add_argument("--stats")
p.add_argument("--vx", type=float, default=0.15); p.add_argument("--seconds", type=float, default=10); p.add_argument("--episodes", type=int, default=3)
a = p.parse_args()
kw = json.load(open(f"{a.run}/config.json")); kw.update(max_push_bw=0.0, obs_noise=False)
env = WalkEnv(**kw); d = env.data
vn = VecNormalize.load(a.stats, DummyVecEnv([lambda: env])); vn.training = vn.norm_reward = False
model = PPO.load(a.model, device="cpu")
mass = float(env.model.body_mass.sum()); g = 9.81
for vx in sorted({0.0, 0.05, 0.1, a.vx}):
    E, D, T, tau2 = 0.0, 0.0, 0.0, 0.0
    for ep in range(a.episodes):
        env.set_command(vx, 0, 0); obs = vn.reset(); env.set_command(vx, 0, 0)
        x0 = d.subtree_com[env.base][:2].copy(); f0 = env._heading()[1][:2].copy()
        for t in range(int(a.seconds / env.control_dt)):
            act, _ = model.predict(obs, deterministic=True); obs, _, done, _ = vn.step(act)
            if t < 50:                                   # skip the first second (start-up transient)
                x0 = d.subtree_com[env.base][:2].copy(); continue
            tau, qd = d.actuator_force, d.qvel[env.dadr]
            E += float(np.sum(np.abs(tau * qd))) * env.control_dt
            tau2 += float(np.sum(tau ** 2)) * env.control_dt
            T += env.control_dt
            if done[0]: break
        D += float((d.subtree_com[env.base][:2] - x0) @ f0)
    P = E / T
    line = f"cmd {vx:.2f} m/s: mean mech. power {P:.2f} W | speed {D / T:.3f} m/s"
    if D > 0.05:
        line += f" | energy per metre {E / D:.1f} J/m | CoT {E / (mass * g * D):.2f}"
    line += f" | holding effort (sum tau^2) {tau2 / T:.2f} N^2m^2"
    print(line)
print(f"(mass {mass:.2f} kg; for comparison a walking human has a mechanical CoT of roughly 0.05-0.1 and small hobby humanoids ~1-5)")
