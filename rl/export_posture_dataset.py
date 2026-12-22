"""Labelled posture dataset for the C++ StateEstimator's posture classifier (johnny-core).

Each row is one 50 Hz sample of what the robot can sense, plus the sim ground truth:
  seq, t, label, gravity_b[3] (world down in base_link), gyro_b[3] (rad/s), q[18] (MJCF coords, policy order),
  dq[18] (rad/s, finite difference of q, as the robot computes it), true: contact_l, contact_r (sole on the floor),
  foot_h_l, foot_h_r (lowest sole point height, m), base_h (base_link origin height, m), com_h (m), tilt_deg.
Labels: Standing, Walking, Squatting, OneLeg, Sitting, LyingFaceUp, LyingFaceDown, LyingSide, Falling.
Label rules (sim truth, applied per sample): see label_* below; transitions are labelled by the rule, not the command.

  ../.mjvenv/bin/python export_posture_dataset.py --out exports/posture
"""
import argparse, csv, json, os, sys
import numpy as np
import mujoco
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from walk_env import WalkEnv
from squat_env import SquatEnv
from oneleg_env import OneLegEnv

XML = "/Users/nagareddy/urdf/with-electronics/johnny_with_electronics/johnny_e1.xml"
os.environ.setdefault("JOHNNY_XML", XML)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stance"))


class Rec:
    def __init__(self, env, fwd_b):
        self.env, self.fwd_b, self.rows, self.prev_q, self.seq = env, np.asarray(fwd_b), [], None, 0

    def new_seq(self):
        self.seq += 1; self.prev_q = None; self.t = 0.0

    def contacts(self):
        e = self.env; m, d = e.model, e.data
        c = [False, False]
        for k in range(d.ncon):
            g1, g2 = int(d.contact[k].geom1), int(d.contact[k].geom2)
            for i, g in enumerate(e.foot_geoms):
                if g in (g1, g2) and m.geom_type[g2 if g == g1 else g1] == mujoco.mjtGeom.mjGEOM_PLANE:
                    c[i] = True
        return c

    def sample(self, label_fn, dt=0.02):
        e = self.env; m, d = e.model, e.data
        R = d.xmat[e.base].reshape(3, 3)
        grav = -R[2, :]
        gyro = d.sensordata[e.gyro_adr:e.gyro_adr + 3].copy()
        q = d.qpos[e.qadr].copy()
        dq = np.zeros_like(q) if self.prev_q is None else (q - self.prev_q) / dt
        self.prev_q = q
        fh = [e._geom_bottom(g) for g in e.foot_geoms]
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        c = self.contacts()
        info = dict(grav=grav, gyro=gyro, tilt=tilt, fh=fh, c=c, base_h=float(d.xpos[e.base][2]),
                    com_h=float(d.subtree_com[e.base][2]))
        lab = label_fn(info)
        if lab is not None:
            self.rows.append([self.seq, round(self.t, 3), lab, *grav, *gyro, *q, *dq, int(c[0]), int(c[1]),
                              *fh, info["base_h"], info["com_h"], tilt])
        self.t += dt

    def lying(self, info):
        f = float(self.fwd_b @ info["grav"])         # forward axis pointing down = chest to the floor
        return "LyingFaceDown" if f > 0.7 else ("LyingFaceUp" if f < -0.7 else "LyingSide")


def load_policy(env, run):
    vn = VecNormalize.load(f"{run}/vecnormalize.pkl", DummyVecEnv([lambda: env])); vn.training = vn.norm_reward = False
    return vn, PPO.load(f"{run}/final_model.zip", device="cpu")


def run_policy(env, vn, model, rec, n, label_fn, obs):
    for _ in range(n):
        act, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, term, _, _ = env.step(act[0])
        rec.sample(label_fn)
        if term:
            return obs, False
    return obs, True


def cfg(run):
    kw = json.load(open(f"{run}/config.json")); kw = kw.get("env_kwargs", kw)
    kw.update(obs_noise=False, max_push_bw=0.0); return kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exports/posture")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, counts = [], {}

    # ---------- walking / standing (omni_e1t) ----------
    env = WalkEnv(**cfg("runs/omni_e1t")); vn, model = load_policy(env, "runs/omni_e1t")
    rec = Rec(env, env.fwd_b)
    for seed in range(a.seeds):
        for cmd in [(0, 0, 0), (0.15, 0, 0), (-0.1, 0, 0), (0, 0, 0.5), (0, 0.06, 0), (0.12, 0, 0.3)]:
            rec.new_seq(); obs = env.reset(seed=seed)[0]; env.set_command(*cmd); obs = env._obs()
            moving = any(abs(x) > 0.02 for x in cmd)
            # Walking only once the gait has started (0.5 s) and while a foot is up or the clock runs
            lab = (lambda i, r=rec: ("Walking" if r.t > 0.5 else None)) if moving else (lambda i: "Standing")
            run_policy(env, vn, model, rec, 300, lab, obs)

    # ---------- squat ----------
    env = SquatEnv(**cfg("runs/squat_e1")); vn, model = load_policy(env, "runs/squat_e1")
    rec2 = Rec(env, env.fwd_b); rec2.seq = rec.seq
    for seed in range(a.seeds):
        rec2.new_seq(); env.set_depth(0.0); obs = env.reset(seed=seed)[0]
        for depth, s in [(1.0, 3.5), (0.0, 3.0), (0.6, 3.0), (0.0, 2.0)]:
            env.set_depth(depth); obs = env._obs()
            lab = lambda i, e=env: "Squatting" if e.depth_ref > 0.3 else ("Standing" if e.depth_ref < 0.05 else None)
            obs, ok = run_policy(env, vn, model, rec2, int(s / 0.02), lab, obs)

    # ---------- one leg ----------
    env = OneLegEnv(**cfg("runs/oneleg_e1")); vn, model = load_policy(env, "runs/oneleg_e1")
    rec3 = Rec(env, env.fwd_b); rec3.seq = rec2.seq
    for seed in range(a.seeds):
        rec3.new_seq(); env.set_side(0); obs = env.reset(seed=seed)[0]
        for side, s in [(1, 5.0), (0, 3.0), (-1, 5.0), (0, 3.0)]:
            env.set_side(side); obs = env._obs()
            lab = lambda i, e=env: "OneLeg" if e.p > 1.7 else ("Standing" if e.p < 0.05 else None)
            obs, ok = run_policy(env, vn, model, rec3, int(s / 0.02), lab, obs)

    # ---------- sit (keyframe script), lying, falling (open loop) ----------
    import sit_script as ss
    sitc = json.load(open(os.path.join(os.path.dirname(__file__), "..", "stance", "keyframes", "sit_script_sitc_e1.json")))
    P = ss.SitPlayer(); e = P.env
    rec4 = Rec(e, -np.array([0, 1.0, 0]) if not hasattr(e, "fwd_b") else e.fwd_b); rec4.seq = rec3.seq
    fwd = rec4.fwd_b

    def settled_label(rec, lying_ok=True):
        st = {"still": 0}
        def f(i):
            moving = np.abs(i["gyro"]).max() > 0.3
            st["still"] = 0 if moving else st["still"] + 1
            if i["tilt"] > 55 and st["still"] >= 10:
                return rec.lying(i)
            return "Falling" if i["tilt"] > 25 and moving else None
        return f

    for seed in range(a.seeds):
        # sit: label Sitting once the script is done and the robot is still and not tilted much
        rec4.new_seq(); P.reset_standing(seed)
        st = {"k": 0, "T": sum(sitc["durs"])}
        def per_step(tt, T, st=st):
            i_lab = (lambda i: "Sitting" if tt > st["T"] + 0.3 and i["base_h"] < 0.12 else
                     ("Standing" if tt < 0.1 else None))
            rec4.sample(i_lab)
        P.play(sitc["frames"], sitc["durs"], 2.0, per_step=per_step)

        # falls: start standing, tip the base 20-35 deg in a random direction with the servos holding the pose,
        # then hold the last targets until it lies still
        rng = np.random.default_rng(100 + seed)
        for direction in (0, np.pi / 2, np.pi, -np.pi / 2):
            rec4.new_seq(); P.reset_standing(seed)
            m, d = e.model, e.data
            ax = np.array([np.cos(direction), np.sin(direction), 0.0]); ang = np.radians(rng.uniform(20, 35))
            qr = np.zeros(4); mujoco.mju_axisAngle2Quat(qr, ax, ang)
            qn = np.zeros(4); mujoco.mju_mulQuat(qn, qr, d.qpos[3:7].copy()); d.qpos[3:7] = qn
            mujoco.mj_forward(m, d); d.qpos[2] -= e._lowest_vertex() - 0.002
            lab = settled_label(rec4)
            for _ in range(int(4.0 / e.control_dt)):
                for _ in range(e.substeps):
                    e._servo_limits(); mujoco.mj_step(m, d)
                rec4.sample(lab)

    for r in (rec, rec2, rec3, rec4):
        rows += r.rows
    for r in rows:
        counts[r[2]] = counts.get(r[2], 0) + 1
    names = list(WalkEnv(**cfg("runs/omni_e1t")).joint_names)
    hdr = (["seq", "t", "label", "grav_x", "grav_y", "grav_z", "gyro_x", "gyro_y", "gyro_z"] + [f"q_{n}" for n in names]
           + [f"dq_{n}" for n in names] + ["contact_l", "contact_r", "foot_h_l", "foot_h_r", "base_h", "com_h", "tilt_deg"])
    with open(f"{a.out}/posture.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr)
        for r in rows:
            w.writerow([x if isinstance(x, (str, int)) else round(float(x), 6) for x in r])
    json.dump({"counts": counts, "columns": hdr, "fwd_b": np.asarray(fwd).tolist(),
               "notes": "dq is a finite difference of q at 50 Hz; contact/foot_h/base_h/com_h are sim truth for "
                        "testing, not available on the robot. Unlabelled transition samples are omitted."},
              open(f"{a.out}/README.json", "w"), indent=1)
    print(counts, len(rows))


if __name__ == "__main__":
    main()
