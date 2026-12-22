"""Export getup3_e1 (keyframe script reference + residual policy, getup2_env.GetUp2Env) for johnny-core.

Same file set and weight format as export_policy.py (format johnny-policy/1, skill "getup"):
  policy.json  - joint order, q_default, ctrl range, residual scale, obs layout (80), obs_norm, actor table,
                 skill_params: the ABSOLUTE keyframe tables (rollover + prone), durations, retry rule, chest axis
  weights.bin  - float32 LE
  golden.jsonl - face-down and face-up rollouts (with retries if they happen). Each row: skill_state_prev
                 {t, mode, tries, T_script, q0} -> obs_raw, obs_norm, action_mean, a, a_f, ref_offsets (= q_ref(t+dt) - q_default),
                 q_target, skill_state (after step).

Runtime (per 0.02 s step; t = time since the attempt started, BEFORE the step):
  keys  = [q0] + (face-up: rollover_keys) + prone_keys ;  times = cumsum([0] + durs)
  q_ref(x) = min-jerk between neighbouring keys; hold the last key after T_script
  obs extra = [q_ref(t) - q_default (18), min(1, t / T_script), face_up]
  a_f = 0.6 a + 0.4 a_f ;  target = clip(clip(q_ref(t+dt) + res * a_f, prev ± 40*dt), ctrl range)
  t += dt
  retry (tries < 2): t >= T_script + 1 s, not standing, COM height < 0.6 h0  ->  mode = face-down if chest axis points
        down (-(R @ axis_f)_z > 0.5) else face-up; q0 = current joint pos; t = 0; tries += 1

  ../.mjvenv/bin/python export_getup.py --run runs/getup3_e1 --out exports/getup3_e1
"""
import argparse, hashlib, json, os
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from getup2_env import GetUp2Env
from export_policy import numpy_actor


def state(env):
    return {"t": float(env._t()), "mode": int(env.mode), "face_up": bool(env.mode == 0), "tries": int(env.tries),
            "T_script": float(env.T_script), "q0": env.ref_keys[0].tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/getup3_e1"); ap.add_argument("--out", default="exports/getup3_e1")
    ap.add_argument("--episodes", type=int, default=2, help="per start mode")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    kw = json.load(open(f"{a.run}/config.json")); kw.update(obs_noise=False, servo_rand=0.0)
    env = GetUp2Env(**kw)
    vn = VecNormalize.load(f"{a.run}/vecnormalize.pkl", DummyVecEnv([lambda: env])); vn.training = vn.norm_reward = False
    model_path = f"{a.run}/final_model.zip"; pol = PPO.load(model_path, device="cpu").policy

    lin = [m for m in pol.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)] + [pol.action_net]
    layers, table, blob, off = [], [], [], 0
    for i, L in enumerate(lin):
        W = L.weight.detach().numpy().astype(np.float32); b = L.bias.detach().numpy().astype(np.float32)
        layers.append((W.astype(np.float64), b.astype(np.float64)))
        for name, t in ((f"l{i}.weight", W), (f"l{i}.bias", b)):
            table.append({"name": name, "shape": list(t.shape), "offset_floats": off, "count": int(t.size)})
            blob.append(t.ravel()); off += t.size
    open(f"{a.out}/weights.bin", "wb").write(np.concatenate(blob).astype("<f4").tobytes())

    qd = env.q_default
    roll_keys = [(qd + np.asarray(f)).tolist() for f in env.roll["frames"]]
    prone_keys = [env._frame_target(f).tolist() for f in env.prone["frames"]]
    layout, o = [], 0
    for n, k, desc in [("gravity_base", 3, "-R_base[2,:]"), ("gyro", 3, "0.25 * gyro"), ("joint_pos", 18, "q - q_default"),
                       ("joint_vel", 18, "0.05 * qdot"), ("prev_action", 18, "raw clipped a of the previous step"),
                       ("ref", 18, "q_ref(t) - q_default"), ("progress", 1, "min(1, t / T_script)"),
                       ("face_up", 1, "1 if the current attempt starts with the roll-over")]:
        layout.append({"name": n, "start": o, "size": k, "desc": desc}); o += k
    assert o == env.observation_space.shape[0]
    pj = {"format": "johnny-policy/1", "run": "getup3_e1", "skill": "getup",
          "source": {"model": model_path, "model_sha256": hashlib.sha256(open(model_path, "rb").read()).hexdigest(),
                     "xml": kw.get("xml_path")},
          "control_dt": env.control_dt, "joint_names": list(env.joint_names), "q_default": qd.tolist(),
          "ctrl_lo": np.asarray(env.ctrl_lo).tolist(), "ctrl_hi": np.asarray(env.ctrl_hi).tolist(),
          "action_scale": env.res.tolist(), "obs_dim": o, "obs_layout": layout,
          "obs_norm": {"mean": vn.obs_rms.mean.tolist(), "var": vn.obs_rms.var.tolist(), "eps": float(vn.epsilon),
                       "clip": float(vn.clip_obs), "formula": "clip((obs - mean) / sqrt(var + eps), -clip, clip)"},
          "actor": {"layers": [list(L.weight.shape[::-1]) for L in lin], "activation": "ELU(alpha=1)",
                    "output": "linear = action mean"},
          "weights": table, "weights_dtype": "float32 little-endian, row-major [out,in]",
          "controller": {"action_filter": env.action_filter, "max_ctrl_speed": env.max_ctrl_speed * 10.0,
                         "order": ["a = clip(mean, -1, 1)", "a_f = 0.6 a + 0.4 a_f",
                                   "desired = q_ref(t + dt) + action_scale * a_f   (ref_offsets in golden = q_ref(t+dt) - q_default)",
                                   "q_target = clip(desired, prev +- max_ctrl_speed*dt), then ctrl range", "t += dt", "retry rule"],
                         "reset": "a_f = 0, prev_action = 0, t = 0, tries = 0, q0 = current joint pos, q_target_prev = current target"},
          "skill_params": {"rollover_keys": roll_keys, "rollover_durs": list(env.roll["durs"]),
                           "prone_keys": prone_keys, "prone_durs": list(env.prone["durs"]),
                           "minjerk": "x=clip(x,0,1); 10x^3 - 15x^4 + 6x^5",
                           "keys_rule": "keys = [q0] + (rollover_keys if face_up) + prone_keys",
                           "retries": env.retries, "retry_after_s": 1.0, "retry_com_h_frac": 0.6, "hold_s": env.hold_s,
                           "axis_f_base": np.asarray(env.axis_f, dtype=float).tolist(),
                           "mode_rule": "face_down (mode 1) if -(R_base @ axis_f)_z > 0.5 else face_up (mode 0)",
                           "standing_rule": "only feet touch the floor, up_z > 0.9, COM height > 0.85 h0",
                           "fall_detection": "OFF during get-up",
                           "scripts": {"prone": kw.get("prone_script"), "rollover": kw.get("rollover_script")}}}

    rows, k, max_diff, results = [], 0, 0.0, []
    # retry episodes: physics perturbed (servo params +-30 %, side starts) so that the first attempt fails; the C++
    # runtime only replays obs, so the perturbation does not matter to it. Seeds found by search (4: supine, 29: left side).
    kw_r = dict(kw, servo_rand=0.3, side_p=0.3); env_r = GetUp2Env(**kw_r)
    vn_r = VecNormalize.load(f"{a.run}/vecnormalize.pkl", DummyVecEnv([lambda: env_r])); vn_r.training = False
    episodes = [(f"{mn}_{ep}", env, vn, probs, 100 + ep) for mn, probs in (("face_down", (0, 1, 0, 0)), ("face_up", (1, 0, 0, 0)))
                for ep in range(a.episodes)] + [("retry_supine_s4", env_r, vn_r, None, 4), ("retry_side_s29", env_r, vn_r, None, 29)]
    for name, env, vn, probs, seed in episodes:
        if probs is not None:
            env.mode_probs = np.asarray(probs, dtype=float)
        if True:
            obs = env.reset(seed=seed)[0]
            while True:
                on = vn.normalize_obs(obs[None])[0]
                with torch.no_grad():
                    mean = pol.get_distribution(torch.as_tensor(on[None], dtype=torch.float32)).distribution.mean[0].numpy()
                max_diff = max(max_diff, float(np.abs(numpy_actor(layers, on.astype(np.float64)) - mean).max()))
                st = state(env)
                ref_next = env._ref(env._t() + env.control_dt)
                row = {"k": k, "episode": name, "skill_state_prev": st, "a_f_prev": env.a_filt.tolist(),
                       "q_target_prev": env.target.tolist(), "obs_raw": obs.tolist(), "obs_norm": on.tolist(),
                       "action_mean": mean.tolist()}
                obs, _, term, trunc, info = env.step(mean)
                row.update(a=np.clip(mean, -1, 1).tolist(), a_f=env.a_filt.tolist(),
                           ref_offsets=(ref_next - qd).tolist(), q_target=env.target.tolist(), skill_state=state(env))
                rows.append(row); k += 1
                if term or trunc:
                    results.append({"episode": name, "standing": bool(info["standing"]),
                                    "tries": info["tries"], "steps": env.steps})
                    break
    with open(f"{a.out}/golden.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    pj["golden"] = {"steps": len(rows), "episodes": results, "numpy_vs_torch_max_abs": max_diff, "tolerance": 1e-5}
    json.dump(pj, open(f"{a.out}/policy.json", "w"), indent=1)
    print(f"{a.out}: {len(rows)} rows, {results}, numpy-vs-torch {max_diff:.2e}")


if __name__ == "__main__":
    main()
