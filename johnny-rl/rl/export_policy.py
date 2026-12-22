"""Export a trained walking-family policy (WalkEnv: omni_e1t, run_e1b, ...) for the C++ core (johnny-core).

Writes to <out>/:
  policy.json   everything the robot needs besides the weights: joint order, rest pose, ranges, scales, obs layout,
                VecNormalize stats, controller constants, reference-gait gains, frames, and the weight tensor table.
  weights.bin   float32 little-endian, tensors back to back in the order of policy.json["weights"] (row-major [out, in]).
  golden.jsonl  one line per 50 Hz control step of a deterministic sim rollout with a command schedule:
                obs_raw -> obs_norm -> action_mean -> a (clipped) -> a_f -> ref_offsets -> q_target, plus the state needed
                to recompute each stage on its own (phase, cmd, standing, q_target_prev, a_f_prev).
                The C++ runtime must reproduce every field to max|diff| < 1e-5.

Usage (from rl/):
  ../.mjvenv/bin/python export_policy.py --run runs/omni_e1t --out exports/omni_e1t
"""
import argparse, json, os, hashlib
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from walk_env import WalkEnv
from squat_env import SquatEnv
from oneleg_env import OneLegEnv

# Command schedule for the golden rollout: (seconds, vx, vy, yaw). Covers stand, walk fwd/back, spin, sidestep, arc.
SCHEDULE = [(1.0, 0, 0, 0), (3.0, 0.15, 0, 0), (1.0, 0, 0, 0), (2.0, -0.10, 0, 0), (2.0, 0, 0, 0.5),
            (2.0, 0, 0.06, 0), (2.0, 0.12, 0, 0.3), (1.0, 0, 0, 0)]


DEFAULT_SCHED = {"walk": SCHEDULE,
                 "squat": [(1.0, 0.0), (3.5, 1.0), (3.5, 0.0), (3.0, 0.5), (3.0, 0.0)],
                 "oneleg": [(1.0, 0), (5.0, 1), (3.0, 0), (5.0, -1), (3.0, 0)]}


def skill_state(env, skill):
    """Internal skill state the robot must carry between steps (beyond a_f / q_target)."""
    if skill == "squat":
        return {"depth_cmd": float(env.depth_cmd), "depth_ref": float(env.depth_ref),
                "depth_from": float(env.depth_from), "move_t": float(min(env.move_t, 1e6))}
    if skill == "oneleg":
        return {"cmd_side": int(env.cmd_side), "side": int(env.side), "p": float(env.p)}
    return {"ref_yaw_note": "see heading_err in obs"}


def skill_params(env, skill):
    if skill == "squat":
        return {"knee_max": env.knee_max, "ankle_share": env.ankle_share, "arm_fwd": env.arm_fwd, "move_s": env.move_s,
                "update": ["move_t += dt (at the START of step, before ref_offsets)",
                           "depth_ref = depth_from + (depth_cmd - depth_from) * minjerk(move_t / move_s)",
                           "new command c: depth_from = depth_ref, depth_cmd = c, move_t = 0",
                           "ref = standing ref (arms down) + knee += knee_max*depth_ref, "
                           "hip_pitch += -(1-ankle_share)*k, ankle_pitch += -ankle_share*k, arm_roll += -arm_fwd*depth_ref"],
                "minjerk": "x=clip(x,0,1); 10x^3 - 15x^4 + 6x^5",
                "reset": "depth_cmd=depth_ref=depth_from=0, move_t=inf"}
    if skill == "oneleg":
        return {"lean": env.lean, "lift_knee": env.lift_knee, "shift_s": env.shift_s, "lift_s": env.lift_s,
                "free_abd": env.free_abd, "ankle_roll_idx": env._ar, "abduction_idx": env._hr,
                "update": "OneLegEnv._advance(dt) at the START of step, then _ref_offsets (see rl/oneleg_env.py; "
                          "reimplemented in rl/verify_export.py)",
                "cmd_side": "+1 stand on LEFT leg (right lifts), -1 stand on RIGHT, 0 both feet",
                "reset": "cmd_side=side=0, p=0"}
    return {}


def numpy_actor(layers, x):
    for i, (W, b) in enumerate(layers):
        x = W @ x + b
        if i < len(layers) - 1:
            x = np.where(x > 0, x, np.expm1(x))   # ELU(alpha=1)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--stats", default=None)
    ap.add_argument("--skill", default="walk", choices=["walk", "squat", "oneleg"])
    ap.add_argument("--schedule", default=None,
                    help='JSON list: walk [s, vx, vy, yaw] | squat [s, depth 0..1] | oneleg [s, side -1/0/+1]')
    a = ap.parse_args()
    model_path = a.model or f"{a.run}/final_model.zip"
    stats_path = a.stats or f"{a.run}/vecnormalize.pkl"
    os.makedirs(a.out, exist_ok=True)

    kw = json.load(open(f"{a.run}/config.json")); kw = kw.get("env_kwargs", kw)
    kw.update(obs_noise=False, max_push_bw=0.0)
    env = {"walk": WalkEnv, "squat": SquatEnv, "oneleg": OneLegEnv}[a.skill](**kw)
    if hasattr(env, "randomize"):
        env.randomize = False
    vn = VecNormalize.load(stats_path, DummyVecEnv([lambda: env])); vn.training = vn.norm_reward = False
    model = PPO.load(model_path, device="cpu")
    pol = model.policy

    # ---- weights ----
    lin = [m for m in pol.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)] + [pol.action_net]
    acts = {type(m).__name__ for m in pol.mlp_extractor.policy_net if not isinstance(m, torch.nn.Linear)}
    assert acts == {"ELU"}, acts
    layers, table, blob, off = [], [], [], 0
    for i, L in enumerate(lin):
        W = L.weight.detach().numpy().astype(np.float32); b = L.bias.detach().numpy().astype(np.float32)
        layers.append((W.astype(np.float64), b.astype(np.float64)))
        for name, t in ((f"l{i}.weight", W), (f"l{i}.bias", b)):
            table.append({"name": name, "shape": list(t.shape), "offset_floats": off, "count": int(t.size)})
            blob.append(t.ravel()); off += t.size
    wbytes = np.concatenate(blob).astype("<f4").tobytes()
    open(f"{a.out}/weights.bin", "wb").write(wbytes)

    # ---- policy.json ----
    m = env.model
    names = list(env.joint_names)
    obs_layout = [("gravity_base", 3, "-R_base[2,:] (world -z in base_link frame)"),
                  ("gyro", 3, "0.25 * gyro (rad/s, base_link axes)"),
                  ("command", 3, "[vx*4, vy*4, yaw*1] (m/s, m/s, rad/s, heading frame)"),
                  ("joint_pos", 18, "q - q_default (rad, MJCF coords)"),
                  ("joint_vel", 18, "0.05 * qdot (rad/s)"),
                  ("prev_action", 18, "raw clipped action a of the previous step"),
                  ("clock", 2, "[sin, cos](2*pi*phase); [0,0] while standing"),
                  ("heading_err", 1, "clip(wrap(yaw - ref_yaw), -1, 1)")]
    if a.skill == "squat":
        obs_layout = obs_layout[:2] + obs_layout[3:6] + [
            ("skill", 4, "[depth_cmd, depth_ref, moving*sign(depth_cmd-depth_from), min(1, move_t/move_s)]")]
    elif a.skill == "oneleg":
        obs_layout = obs_layout[:2] + obs_layout[3:6] + [
            ("skill", 4, "[cmd_side, side, s, l]  (s = minjerk(min(p,1)), l = minjerk(max(p-1,0)))")]
    o, layout = 0, []
    for n, k, desc in obs_layout:
        layout.append({"name": n, "start": o, "size": k, "desc": desc}); o += k
    assert o == env.observation_space.shape[0], o
    pj = {
        "format": "johnny-policy/1",
        "run": os.path.basename(os.path.normpath(a.run)),
        "source": {"model": model_path, "stats": stats_path,
                   "model_sha256": hashlib.sha256(open(model_path, "rb").read()).hexdigest(),
                   "xml": kw.get("xml_path")},
        "control_dt": env.control_dt,
        "joint_names": names,
        "joint_names_note": "MJCF order = obs/action order. '<side>-hip-yaw' rotates about the FORWARD axis (abduction), "
                            "'<side>-hip-roll' about the VERTICAL axis (yaw). Map servos by axis.",
        "q_default": env.q_default.tolist(),
        "ctrl_lo": np.asarray(env.ctrl_lo).tolist(), "ctrl_hi": np.asarray(env.ctrl_hi).tolist(),
        "action_scale": env.scale_vec.tolist(),
        "obs_dim": o, "obs_layout": layout,
        "obs_norm": {"mean": vn.obs_rms.mean.tolist(), "var": vn.obs_rms.var.tolist(),
                     "eps": float(vn.epsilon), "clip": float(vn.clip_obs),
                     "formula": "clip((obs - mean) / sqrt(var + eps), -clip, clip)"},
        "actor": {"layers": [list(L.weight.shape[::-1]) for L in lin], "activation": "ELU(alpha=1)",
                  "output": "linear = action mean (deterministic); log_std ignored"},
        "weights": table, "weights_dtype": "float32 little-endian, row-major [out,in]",
        "controller": {
            "order": ["a = clip(action_mean, -1, 1)",
                      "a_f = action_filter*a + (1-action_filter)*a_f",
                      "desired = q_default + ref_offsets(phase, cmd, standing) + action_scale*a_f",
                      "q_target = clip(desired, q_target_prev - max_ctrl_speed*dt, q_target_prev + max_ctrl_speed*dt)",
                      "q_target = clip(q_target, ctrl_lo, ctrl_hi)",
                      "(send q_target, wait dt)",
                      "phase = 0 if standing else (phase + dt/gait_period) mod 1",
                      "ref_yaw = wrap(ref_yaw + cmd_yaw*dt); heading_err = wrap(yaw - ref_yaw)",
                      "prev_action = a; build next obs"],
            "action_filter": env.action_filter, "max_ctrl_speed": env.max_ctrl_speed,
            "standing_rule": "|vx|<0.03 and |vy|<0.03 and |yaw|<0.1",
            "reset": "a_f=0, prev_action=0, q_target_prev=q_default, phase=0, ref_yaw=current yaw, heading_err=0",
        },
        "ref_gait": {
            "gait_period": env.gait_period, "stance_frac": env.stance_frac, "leg_len": env.leg_len,
            "ref_roll": env.ref_roll, "ref_lift": env.ref_lift, "ref_stride": env.ref_stride,
            "ref_sway_lead": env.ref_sway_lead, "ref_arm_down": env.ref_arm_down, "ref_arm_swing": env.ref_arm_swing,
            "ref_turn": getattr(env, "ref_turn", 0.0), "ref_side": getattr(env, "ref_side", 0.0),
            "joint_idx": {"hip_pitch": env._jref["hip-pitch"], "knee": env._jref["knee"],
                          "ankle_pitch": env._jref["ankle-pitch"], "hip_roll_sway": env._jref["hip-roll"],
                          "ankle_roll": env._jref["ankle-roll"], "yaw_turn": env._jyaw, "abduction": env._jabd,
                          "ankle_roll_side": env._jaroll, "arm_pitch": env._jarm["pitch"], "arm_roll": env._jarm["roll"]},
            "joint_idx_note": "each list is [left, right]; left leg phase = phase, right = phase + 0.5",
            "reference_impl": "rl/walk_env.py WalkEnv._ref_offsets (golden.jsonl has ref_offsets per step)",
        },
        "skill": a.skill,
        "skill_params": skill_params(env, a.skill),
        "frames": {"base_body": "base_link", "imu_site": "imu_site on base_link, no rotation: gyro in base_link axes",
                   "fwd_b": np.asarray(env.fwd_b).tolist(),
                   "gravity_obs_nominal": None},
    }

    # ---- golden rollout ----
    obs = env.reset(seed=0)[0]
    pj["frames"]["gravity_obs_nominal"] = obs[:3].tolist()
    rows, max_diff = [], 0.0
    sched = json.loads(a.schedule) if a.schedule else DEFAULT_SCHED[a.skill]
    k, fell = 0, False
    for seg in sched:
        n = int(round(seg[0] / env.control_dt))
        if a.skill == "walk":
            env.set_command(*seg[1:4])
        elif a.skill == "squat":
            env.set_depth(float(seg[1]))
        else:
            env.set_side(int(seg[1]))
        obs = env._obs()   # command changed -> rebuild obs (standing flag/clock may change)
        cmd = env.cmd
        for _ in range(n):
            on = vn.normalize_obs(obs[None])[0]
            with torch.no_grad():
                mean = pol.get_distribution(torch.as_tensor(on[None], dtype=torch.float32)).distribution.mean[0].numpy()
            max_diff = max(max_diff, float(np.abs(numpy_actor(layers, on.astype(np.float64)) - mean).max()))
            row = {"k": k, "cmd": cmd.tolist(), "standing": bool(env.standing), "phase": float(env.phase),
                   "skill_state_prev": skill_state(env, a.skill),
                   "a_f_prev": env.a_filt.tolist(), "q_target_prev": env.target.tolist(),
                   "obs_raw": obs.tolist(), "obs_norm": on.tolist(), "action_mean": mean.tolist()}
            obs, _, term, trunc, info = env.step(mean)
            row.update(a=np.clip(mean, -1, 1).tolist(), a_f=env.a_filt.tolist(),
                       ref_offsets=env._last_ref.tolist(), q_target=env.target.tolist(),
                       skill_state=skill_state(env, a.skill))
            rows.append(row); k += 1
            if term:
                fell = True; break
        if fell:
            break
    with open(f"{a.out}/golden.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    pj["golden"] = {"steps": len(rows), "schedule_s_vx_vy_yaw": sched, "fell": fell,
                    "numpy_vs_torch_max_abs": max_diff, "tolerance": 1e-5}
    json.dump(pj, open(f"{a.out}/policy.json", "w"), indent=1)
    print(f"{a.out}: {len(rows)} golden steps, fell={fell}, numpy-vs-torch {max_diff:.2e}, weights {len(wbytes)} B")


if __name__ == "__main__":
    main()
