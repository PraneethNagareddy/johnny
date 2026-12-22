"""Standalone re-implementation of the robot-side policy runtime from an export (policy.json + weights.bin) ONLY:
no MuJoCo, no SB3, no walk_env import. It replays golden.jsonl and checks every stage. This is the reference
the C++ core should mirror line by line.

  python verify_export.py exports/omni_e1t
"""
import json, sys
import numpy as np

TOL = 1e-5


def load(d):
    pj = json.load(open(f"{d}/policy.json"))
    w = np.fromfile(f"{d}/weights.bin", dtype="<f4")
    t = {e["name"]: w[e["offset_floats"]:e["offset_floats"] + e["count"]].reshape(e["shape"]).astype(np.float64)
         for e in pj["weights"]}
    n = len(pj["actor"]["layers"])
    layers = [(t[f"l{i}.weight"], t[f"l{i}.bias"]) for i in range(n)]
    return pj, layers


def normalize(pj, obs):
    s = pj["obs_norm"]
    return np.clip((obs - np.array(s["mean"])) / np.sqrt(np.array(s["var"]) + s["eps"]), -s["clip"], s["clip"])


def actor(layers, x):
    for i, (W, b) in enumerate(layers):
        x = W @ x + b
        if i < len(layers) - 1:
            x = np.where(x > 0, x, np.expm1(x))
    return x


def smooth_sweep(p, sf, amp):
    """+amp -> -amp linearly over stance, -amp -> +amp by smoothstep over swing (thigh/turn/side shape, sign per use)."""
    if p < sf:
        return amp - 2 * amp * (p / sf)
    s = (p - sf) / (1 - sf)
    return -amp + 2 * amp * (3 * s ** 2 - 2 * s ** 3)


def ref_offsets(pj, phase, cmd, standing):
    g, J = pj["ref_gait"], pj["ref_gait"]["joint_idx"]
    q = np.zeros(len(pj["joint_names"]))
    q[J["arm_pitch"][0]], q[J["arm_pitch"][1]] = g["ref_arm_down"], -g["ref_arm_down"]
    if standing or (g["ref_roll"] == 0 and g["ref_lift"] == 0 and g["ref_stride"] == 0):
        return q
    sf, T = g["stance_frac"], g["gait_period"]
    A = float(np.clip(g["ref_stride"] * cmd[0] * T / (2 * g["leg_len"]), -0.5, 0.5))
    sway = g["ref_roll"] * np.sin(2 * np.pi * (phase - g["ref_sway_lead"]))
    thigh = [0.0, 0.0]
    for leg, off in enumerate((0.0, 0.5)):
        p = (phase + off) % 1.0
        if p < sf:
            th, lift = -A + 2 * A * (p / sf), 0.0
        else:
            s = (p - sf) / (1 - sf)
            th, lift = A - 2 * A * (3 * s ** 2 - 2 * s ** 3), np.sin(np.pi * s)
        thigh[leg] = th
        knee = g["ref_lift"] * lift
        hip = th - 0.5 * knee
        q[J["hip_pitch"][leg]] = hip
        q[J["knee"][leg]] = knee
        q[J["ankle_pitch"][leg]] = -(hip + knee)
        q[J["hip_roll_sway"][leg]] = sway
        q[J["ankle_roll"][leg]] = -sway
    if g["ref_turn"]:
        Y = float(np.clip(g["ref_turn"] * cmd[2] * sf * T / 2, -0.35, 0.35))
        for leg, off in enumerate((0.0, 0.5)):
            q[J["yaw_turn"][leg]] += smooth_sweep((phase + off) % 1.0, sf, Y)
    if g["ref_side"] and abs(cmd[1]) > 1e-3:
        L = float(np.clip(g["ref_side"] * cmd[1] * T / 2 / 0.24, -0.25, 0.25))
        for leg, off in enumerate((0.0, 0.5)):
            lv = smooth_sweep((phase + off) % 1.0, sf, L)
            q[J["abduction"][leg]] += -lv
            q[J["ankle_roll_side"][leg]] += lv
    q[J["arm_roll"][0]] = g["ref_arm_swing"] * thigh[1]
    q[J["arm_roll"][1]] = g["ref_arm_swing"] * thigh[0]
    return q


def minjerk(x):
    x = min(max(x, 0.0), 1.0)
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


def squat_step(pj, st, dt):
    """Advance squat state (start of step) and return ref offsets."""
    P = pj["skill_params"]; J = pj["ref_gait"]["joint_idx"]
    st = dict(st); st["move_t"] += dt
    st["depth_ref"] = st["depth_from"] + (st["depth_cmd"] - st["depth_from"]) * minjerk(st["move_t"] / P["move_s"])
    q = ref_offsets(pj, 0.0, [0, 0, 0], True)
    k = P["knee_max"] * st["depth_ref"]
    for leg in (0, 1):
        q[J["knee"][leg]] += k
        q[J["hip_pitch"][leg]] += -(1.0 - P["ankle_share"]) * k
        q[J["ankle_pitch"][leg]] += -P["ankle_share"] * k
    for r in J["arm_roll"]:
        q[r] += -P["arm_fwd"] * st["depth_ref"]
    return q, st


def oneleg_step(pj, st, dt):
    P = pj["skill_params"]; J = pj["ref_gait"]["joint_idx"]
    st = dict(st); p, cs = st["p"], st["cmd_side"]
    if p == 0.0 and cs != 0:
        st["side"] = cs
    target = 2.0 if (cs != 0 and st["side"] == cs) else 0.0
    if target > p:
        p = min(1.0, p + dt / P["shift_s"]) if p < 1.0 else min(2.0, p + dt / P["lift_s"])
    elif target < p:
        p = max(1.0, p - dt / P["lift_s"]) if p > 1.0 else max(0.0, p - dt / P["shift_s"])
    st["p"] = p
    q = ref_offsets(pj, 0.0, [0, 0, 0], True)
    s_, l_ = minjerk(min(p, 1.0)), minjerk(max(p - 1.0, 0.0))
    g = float(st["side"])
    if g == 0:
        return q, st
    ar, hr = P["ankle_roll_idx"], P["abduction_idx"]
    for j in ar:
        q[j] += -g * P["lean"] * s_
    for j in hr:
        q[j] += g * P["lean"] * s_
    free = 1 if g > 0 else 0
    if P["free_abd"] is not None:
        q[hr[free]] += -g * P["lean"] * s_ * l_ - g * (-P["free_abd"]) * l_
        q[ar[free]] += g * P["lean"] * s_ * l_ + g * (-P["free_abd"]) * l_
    k = P["lift_knee"] * l_
    q[J["knee"][free]] += k
    q[J["hip_pitch"][free]] += -k / 2
    q[J["ankle_pitch"][free]] += -k / 2
    return q, st


def getup_ref(pj, st, t):
    """q_ref(t) for the current attempt: min-jerk through [q0] + (rollover if face-up) + prone keys."""
    P = pj["skill_params"]
    keys = [st["q0"]] + (P["rollover_keys"] if st["face_up"] else []) + P["prone_keys"]
    durs = (P["rollover_durs"] if st["face_up"] else []) + P["prone_durs"]
    times = np.concatenate([[0.0], np.cumsum(durs)])
    if t >= times[-1]:
        return np.array(keys[-1])
    i = min(int(np.searchsorted(times, t, side="right")) - 1, len(times) - 2)
    x = minjerk((t - times[i]) / (times[i + 1] - times[i]))
    return np.array(keys[i]) + (np.array(keys[i + 1]) - np.array(keys[i])) * x


def main(d):
    pj, layers = load(d)
    c = pj["controller"]; dt = pj["control_dt"]
    qd, sc = np.array(pj["q_default"]), np.array(pj["action_scale"])
    lo, hi = np.array(pj["ctrl_lo"]), np.array(pj["ctrl_hi"])
    worst = {}
    for line in open(f"{d}/golden.jsonl"):
        r = json.loads(line)
        on = normalize(pj, np.array(r["obs_raw"]))
        mean = actor(layers, on)
        a = np.clip(mean, -1, 1)
        a_f = c["action_filter"] * a + (1 - c["action_filter"]) * np.array(r["a_f_prev"])
        skill = pj.get("skill", "walk")
        if skill == "getup":
            sp = r["skill_state_prev"]
            ref, st = getup_ref(pj, sp, sp["t"] + dt) - qd, None
            obs_ref = getup_ref(pj, sp, sp["t"]) - qd
            worst["obs_ref_block"] = max(worst.get("obs_ref_block", 0.0), float(np.abs(obs_ref - np.array(r["obs_raw"][60:78])).max()))
        elif skill == "squat":
            ref, st = squat_step(pj, r["skill_state_prev"], dt)
        elif skill == "oneleg":
            ref, st = oneleg_step(pj, r["skill_state_prev"], dt)
        else:
            ref, st = ref_offsets(pj, r["phase"], r["cmd"], r["standing"]), None
        if st is not None:
            for key, v in st.items():
                worst["skill_state"] = max(worst.get("skill_state", 0.0), abs(v - r["skill_state"][key]))
        prev = np.array(r["q_target_prev"]); md = c["max_ctrl_speed"] * dt
        tgt = np.clip(np.clip(qd + ref + sc * a_f, prev - md, prev + md), lo, hi)
        for k, v in (("obs_norm", on), ("action_mean", mean), ("a", a), ("a_f", a_f),
                     ("ref_offsets", ref), ("q_target", tgt)):
            worst[k] = max(worst.get(k, 0.0), float(np.abs(v - np.array(r[k])).max()))
    ok = all(v < TOL for v in worst.values())
    for k, v in worst.items():
        print(f"  {k:12s} max|diff| {v:.2e}")
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
