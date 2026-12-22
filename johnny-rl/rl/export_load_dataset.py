"""Servo-load / contact dataset for johnny-core's ServoOverload and UnexpectedContact thresholds.

Per 50 Hz sample: seq, t, scenario, label, q[18], q_target[18], load[18] (= actuator torque / 3 N m torque limit, signed;
the STS "present load" register is the same quantity in 0.1 % units), accel_b[3] (IMU specific force, m/s^2, base_link
axes, sim sensor), gyro_b[3], ext_force (N, applied push), contact (truth: robot touching the obstacle), contact_body.

Scenarios
  normal (label "normal"): omni_e1t stand/fwd/back/spin/side, run_e1b, squat_e1c, oneleg_e1, getup3_e1 face-down/up,
          sit + scoot back/fwd keyframes  -> the load envelope that must NOT trigger the guards
  walk_into_wall: omni_e1t walks forward 0.15 m/s into a wall 15 cm ahead (label "wall_contact" while touching)
  arm_free / arm_blocked: legs hold the standing pose, the right arm swings forward (arm-roll 0 -> -1.0 rad, 1 s,
          hold 1.5 s, back), with or without a box 5 cm in front of the hand ("blocked" while touching)
  bump: omni_e1t standing, 0.1 s horizontal pushes of 0.05-0.4 body weight on the torso every 2 s ("bump" during the
          push + 0.3 s after)
Temperature is NOT simulated; summary.json gives per-skill RMS torque per joint (the heating input) instead.

  ../.mjvenv/bin/python export_load_dataset.py --out exports/loads
"""
import argparse, csv, json, os, sys
import numpy as np
import mujoco
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from walk_env import WalkEnv
from squat_env import SquatEnv, _minjerk
from oneleg_env import OneLegEnv
from getup2_env import GetUp2Env

XML = "/Users/nagareddy/urdf/with-electronics/johnny_with_electronics/johnny_e1.xml"
os.environ.setdefault("JOHNNY_XML", XML)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stance"))
TORQUE_LIMIT = 3.0


class Rec:
    def __init__(self):
        self.rows, self.seq = [], 0

    def start(self, env, scenario, obstacle=None):
        self.env, self.scenario, self.obstacle = env, scenario, obstacle
        self.seq += 1; self.t = 0.0
        m = env.model
        self.acc_adr = int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_accel")])

    def sample(self, label, ext=0.0):
        e = self.env; m, d = e.model, e.data
        contact, cb = False, ""
        if self.obstacle is not None:
            for c in d.contact[:d.ncon]:
                g = c.geom2 if c.geom1 == self.obstacle else (c.geom1 if c.geom2 == self.obstacle else None)
                if g is not None:
                    contact, cb = True, m.body(m.geom_bodyid[g]).name
        if callable(label):
            label = label(contact)
        acc = d.sensordata[self.acc_adr:self.acc_adr + 3]; gyro = d.sensordata[e.gyro_adr:e.gyro_adr + 3]
        # odometry truth: base_link origin velocity in base_link axes, world xy position, heading yaw of fwd_b
        Rb = d.xmat[e.base].reshape(3, 3)
        v = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, e.base, v, 1)   # local frame: [ang, lin]
        f = Rb @ np.asarray(getattr(e, "fwd_b", (0, -1, 0)), float)
        yaw = float(np.arctan2(f[1], f[0]))
        fc = [False, False]
        for c in d.contact[:d.ncon]:
            for i, g in enumerate(e.foot_geoms):
                if g in (c.geom1, c.geom2) and m.geom_type[c.geom2 if g == c.geom1 else c.geom1] == mujoco.mjtGeom.mjGEOM_PLANE:
                    fc[i] = True
        self.rows.append([self.seq, round(self.t, 3), self.scenario, label, *d.qpos[e.qadr], *d.ctrl,
                          *(d.actuator_force / TORQUE_LIMIT), *acc, *gyro, ext, int(contact), cb,
                          *v[3:6], *d.xpos[e.base][:2], yaw, int(fc[0]), int(fc[1]), *d.subtree_com[e.base][:2]])
        self.t += e.control_dt


def policy(run, cls=WalkEnv, xml=None, **over):
    kw = json.load(open(f"runs/{run}/config.json")); kw.update(obs_noise=False, max_push_bw=0.0, **over)
    if xml:
        kw["xml_path"] = xml
    if cls is GetUp2Env:
        kw.pop("max_push_bw")
    env = cls(**kw)
    vn = VecNormalize.load(f"runs/{run}/vecnormalize.pkl", DummyVecEnv([lambda: env])); vn.training = False
    mdl = PPO.load(f"runs/{run}/final_model.zip", device="cpu")
    return env, (lambda obs: mdl.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0])


def obstacle_xml(name, pos, size):
    spec = mujoco.MjSpec.from_file(XML)
    spec.meshdir = os.path.join(os.path.dirname(XML), spec.meshdir or "")
    b = spec.worldbody.add_body(); b.name = name; b.pos = pos
    g = b.add_geom(); g.name = name; g.type = mujoco.mjtGeom.mjGEOM_BOX; g.size = size
    g.contype = 1; g.conaffinity = 1 | 2 | 4
    path = os.path.abspath(f"exports/loads/_{name}.xml"); open(path, "w").write(spec.to_xml())
    return path


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="exports/loads"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = Rec(); rng = np.random.default_rng(0)

    # ---------------- normal envelope ----------------
    env, act = policy("omni_e1t")
    for cmd in [(0, 0, 0), (0.15, 0, 0), (0.2, 0, 0), (-0.12, 0, 0), (0, 0, 0.5), (0, 0.06, 0), (0.12, 0, 0.3)]:
        R.start(env, f"omni {cmd}"); obs = env.reset(seed=1)[0]; env.set_command(*cmd); env.next_cmd_t = 1e9; obs = env._obs()
        for _ in range(300):
            obs, *_ = env.step(act(obs)); R.sample("normal")
    env_r, act_r = policy("run_e1b")
    R.start(env_r, "run 0.3"); obs = env_r.reset(seed=1)[0]; env_r.set_command(0.3, 0, 0); env_r.next_cmd_t = 1e9; obs = env_r._obs()
    for _ in range(300):
        obs, *_ = env_r.step(act_r(obs)); R.sample("normal")
    es, act_s = policy("squat_e1c", SquatEnv, self_collision=False, arm_contact_w=0.0)
    R.start(es, "squat"); es.set_depth(0.0); obs = es.reset(seed=1)[0]
    for depth, s in [(1.0, 3.5), (0.0, 3.0), (0.6, 3.0)]:
        es.set_depth(depth); obs = es._obs()
        for _ in range(int(s / 0.02)):
            obs, *_ = es.step(act_s(obs)); R.sample("normal")
    eo, act_o = policy("oneleg_e1", OneLegEnv)
    R.start(eo, "oneleg"); eo.set_side(0); obs = eo.reset(seed=1)[0]
    for side, s in [(1, 5.0), (0, 2.5), (-1, 5.0)]:
        eo.set_side(side); obs = eo._obs()
        for _ in range(int(s / 0.02)):
            obs, *_ = eo.step(act_o(obs)); R.sample("normal")
    eg, act_g = policy("getup3_e1", GetUp2Env, servo_rand=0.0)
    for nm, probs in (("getup face-down", (0, 1, 0, 0)), ("getup face-up", (1, 0, 0, 0))):
        eg.mode_probs = np.asarray(probs, float); R.start(eg, nm); obs = eg.reset(seed=1)[0]
        while True:
            obs, _, te, tr, _ = eg.step(act_g(obs)); R.sample("normal")
            if te or tr:
                break
    import scoot_script as SC
    P = SC.ScootPlayer(); pe = P.env
    K = {n: json.load(open(f"exports/keyframes/{n}.json")) for n in ("sit", "scoot_back", "scoot_fwd")}
    names = list(pe.joint_names); lo, hi = np.asarray(pe.ctrl_lo), np.asarray(pe.ctrl_hi)

    def play_kf(kf, hold):
        d = pe.data; fr = [(0.0, d.qpos[pe.qadr].copy())] + [(f["t"], np.array([f["q"][n] for n in names])) for f in kf["keyframes"]]
        for k in range(int((fr[-1][0] + hold) / pe.control_dt)):
            tt = k * pe.control_dt
            if tt >= fr[-1][0]:
                q = fr[-1][1]
            else:
                i = max(j for j in range(len(fr)) if fr[j][0] <= tt)
                q = fr[i][1] + (fr[i + 1][1] - fr[i][1]) * _minjerk((tt - fr[i][0]) / (fr[i + 1][0] - fr[i][0]))
            d.ctrl[:] = np.clip(q, lo, hi)
            for _ in range(pe.substeps):
                pe._servo_limits(); mujoco.mj_step(pe.model, d)
            R.sample("normal")
    R.start(pe, "sit + scoot"); P.reset_standing(1)
    play_kf(K["sit"], 1.0); play_kf(K["scoot_back"], 0.5); play_kf(K["scoot_fwd"], 0.5)

    # ---------------- walk into a wall ----------------
    ew, act_w = policy("omni_e1t", xml=obstacle_xml("wall", [0, -0.15, 0.2], [0.5, 0.01, 0.2]))
    wall = mujoco.mj_name2id(ew.model, mujoco.mjtObj.mjOBJ_GEOM, "wall")
    ew.model.geom_contype[wall], ew.model.geom_conaffinity[wall] = 1, 1    # env filtering reset it: collide like the floor
    for seed in range(3):
        R.start(ew, "walk_into_wall", wall); obs = ew.reset(seed=seed)[0]; ew.set_command(0.15, 0, 0); ew.next_cmd_t = 1e9; obs = ew._obs()
        for _ in range(300):
            obs, _, term, _, _ = ew.step(act_w(obs)); R.sample(lambda c: "wall_contact" if c else "normal")
            if term:
                break

    # ---------------- arm swing free / blocked (legs hold the standing pose, no policy) ----------------
    eb0 = WalkEnv(**dict(json.load(open("runs/omni_e1t/config.json")), obs_noise=False, max_push_bw=0.0))
    mujoco.mj_resetData(eb0.model, eb0.data); eb0.data.qpos[eb0.qadr] = eb0.q_default + eb0._ref_offsets()
    mujoco.mj_kinematics(eb0.model, eb0.data)
    hand = mujoco.mj_name2id(eb0.model, mujoco.mjtObj.mjOBJ_BODY, "right_eblow_joint_1")
    # put the box where the elbow link's COM is at mid-swing (arm-roll -0.5 of the -1.0 swing), so the arm hits it
    Jr = eb0.joint_names.index("right-arm-roll"); qm = eb0.q_default + eb0._ref_offsets(); qm[Jr] += -0.6
    eb0.data.qpos[eb0.qadr] = qm; mujoco.mj_kinematics(eb0.model, eb0.data); mujoco.mj_comPos(eb0.model, eb0.data)
    box_pos = eb0.data.xipos[hand].tolist()
    for blocked in (False, True):
        xml = obstacle_xml("box", box_pos, [0.04, 0.04, 0.05]) if blocked else None
        e = WalkEnv(**dict(json.load(open("runs/omni_e1t/config.json")), obs_noise=False, max_push_bw=0.0, **({"xml_path": xml} if xml else {})))
        box = mujoco.mj_name2id(e.model, mujoco.mjtObj.mjOBJ_GEOM, "box") if blocked else None
        if box is not None:
            e.model.geom_contype[box], e.model.geom_conaffinity[box] = 1, 1
        J = e.joint_names.index("right-arm-roll")
        for seed in range(3):
            e.reset(seed=seed); e.set_command(0, 0, 0); q_st = e.q_default + e._ref_offsets()
            mujoco.mj_resetData(e.model, e.data); e.data.qpos[e.qadr] = q_st; mujoco.mj_forward(e.model, e.data)
            R.start(e, "arm_blocked" if blocked else "arm_free", box)
            amp = -1.0
            for k in range(int(5.0 / 0.02)):
                t = k * 0.02
                x = _minjerk((t - 0.5) / 1.0) if t < 3.0 else 1 - _minjerk((t - 3.0) / 1.0)
                q = q_st.copy(); q[J] += amp * x
                e.data.ctrl[:] = np.clip(q, e.ctrl_lo, e.ctrl_hi)
                for _ in range(e.substeps):
                    e._servo_limits(); mujoco.mj_step(e.model, e.data)
                R.sample(lambda c: "arm_blocked" if c else "normal")

    # ---------------- bumps while standing under the policy ----------------
    env, act = policy("omni_e1t")
    for seed in range(3):
        R.start(env, "bump"); obs = env.reset(seed=seed)[0]; env.set_command(0, 0, 0); env.next_cmd_t = 1e9; obs = env._obs()
        env.push = None; env.next_push_t = 1e9
        tags = []
        for k in range(int(16 / 0.02)):
            t = k * 0.02; ext = 0.0; d = env.data
            ph = (t - 1.0) % 2.0 if t > 1.0 else -1
            if 0 <= ph < 0.1:
                if not tags or tags[-1][0] != int((t - 1.0) // 2):
                    ang = rng.uniform(0, 2 * np.pi); mag = rng.uniform(0.05, 0.4) * env.weight
                    tags.append((int((t - 1.0) // 2), np.array([np.cos(ang), np.sin(ang), 0.0]) * mag))
                ext = float(np.linalg.norm(tags[-1][1]))
            force = tags[-1][1] if (tags and 0 <= ph < 0.1) else np.zeros(3)
            # the env clears qfrc_applied each substep (_apply_push), so apply through xfrc_applied
            d.xfrc_applied[env.base, :3] = force
            obs, _, term, _, _ = env.step(act(obs))
            R.sample("bump" if 0 <= ph < 0.4 else "normal", ext)
            if term:
                break
        env.data.xfrc_applied[:] = 0

    names = list(env.joint_names)
    hdr = (["seq", "t", "scenario", "label"] + [f"q_{n}" for n in names] + [f"qt_{n}" for n in names] +
           [f"load_{n}" for n in names] + ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z", "ext_force_N", "contact", "contact_body",
            "base_vx_b", "base_vy_b", "base_vz_b", "base_x_w", "base_y_w", "yaw_w", "foot_contact_l", "foot_contact_r", "com_x_w", "com_y_w"])
    with open(f"{a.out}/loads.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(hdr)
        for r in R.rows:
            w.writerow([x if isinstance(x, str) else round(float(x), 5) for x in r])
    # summary: per scenario family, per joint |load| p50/p95/p99/max and RMS torque (N m)
    rows = R.rows; L = np.array([r[4 + 36:4 + 54] for r in rows], float); sc = [r[2].split(" ")[0] for r in rows]; lab = [r[3] for r in rows]
    summ = {}
    for fam in sorted(set(sc)):
        idx = [i for i, s in enumerate(sc) if s == fam and lab[i] == "normal"]
        if not idx:
            continue
        X = np.abs(L[idx])
        summ[fam] = {n: {"p50": round(float(np.percentile(X[:, j], 50)), 3), "p95": round(float(np.percentile(X[:, j], 95)), 3),
                         "p99": round(float(np.percentile(X[:, j], 99)), 3), "max": round(float(X[:, j].max()), 3),
                         "rms_Nm": round(float(np.sqrt(np.mean((L[idx, j] * TORQUE_LIMIT) ** 2))), 3)} for j, n in enumerate(names)}
    acc = np.array([r[4 + 54:4 + 57] for r in rows], float)
    jolt = {}
    for l in sorted(set(lab)):
        idx = [i for i, x in enumerate(lab) if x == l]
        dev = np.abs(np.linalg.norm(acc[idx], axis=1) - 9.81)
        jolt[l] = {"n": len(idx), "acc_dev_p50": round(float(np.percentile(dev, 50)), 2), "acc_dev_p99": round(float(np.percentile(dev, 99)), 2),
                   "acc_dev_max": round(float(dev.max()), 2)}
    counts = {}
    for s, l in zip([r[2] for r in rows], lab):
        counts.setdefault(s.split(" ")[0], {}).setdefault(l, 0); counts[s.split(" ")[0]][l] += 1
    json.dump({"columns": hdr, "load_definition": "actuator torque / 3 N m (signed); STS present-load register ~ same in 0.1 % units",
               "counts": counts, "normal_load_by_family": summ, "accel_deviation_by_label": jolt,
               "notes": ["temperature is not simulated; use rms_Nm as the heating input",
                         "sim servo model: kp 17, damping 0.64, 3 N m stall, 4.7 rad/s; real load readings will differ - re-fit after sysid"]},
              open(f"{a.out}/summary.json", "w"), indent=1)
    print(counts); print(json.dumps(jolt, indent=1))


if __name__ == "__main__":
    main()
