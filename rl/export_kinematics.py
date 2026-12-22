"""Export Johnny's kinematic tree (from the sim MJCF) for the C++ StateEstimator, plus golden forward-kinematics poses.

Writes <out>/kinematics.json:
  bodies[]: name, parent, pos (m) + quat (w,x,y,z) of the body frame in its parent's frame, mass, com (body frame),
            joint (name, policy index 0..17, axis + anchor in the body frame, range)   -- MuJoCo convention:
            X_child = X_parent * T(pos) * R(quat) * [rotate by q about axis through anchor]
  feet: per foot body: sole contact polygon (convex hull of the lowest mesh vertices) in the FOOT body frame
  golden[]: q (18, MJCF coords, policy order) -> every body's pos/quat in the base_link frame, every sole point in
            the base_link frame, whole-robot COM in the base_link frame.

  ../.mjvenv/bin/python export_kinematics.py --out exports/kinematics
"""
import argparse, json, os
import numpy as np
import mujoco
from humanoid_env import PushRecoveryEnv, FOOT_BODIES, BASE_BODY

XML = "/Users/nagareddy/urdf/with-electronics/johnny_with_electronics/johnny_e1.xml"


def hull2d(pts):
    pts = sorted(set(map(tuple, np.round(pts, 6))))
    if len(pts) < 3:
        return pts
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def to_base(d, b_base, p, R=None):
    Rb = d.xmat[b_base].reshape(3, 3); pb = d.xpos[b_base]
    pr = Rb.T @ (p - pb)
    if R is None:
        return pr
    q = np.zeros(4); mujoco.mju_mat2Quat(q, (Rb.T @ R).ravel())
    return pr, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default=XML)
    ap.add_argument("--out", default="exports/kinematics")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env = PushRecoveryEnv(a.xml, max_push_bw=0.0, obs_noise=False, randomize=False)
    m, d = env.model, env.data
    names = list(env.joint_names)
    qadr = np.asarray(env.qadr)
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY)

    bodies = []
    for b in range(1, m.nbody):
        if m.body_rootid[b] != m.body_rootid[base]:
            continue   # floor / static stuff
        e = {"name": m.body(b).name, "parent": m.body(m.body_parentid[b]).name if m.body_parentid[b] else None,
             "pos": m.body_pos[b].tolist(), "quat_wxyz": m.body_quat[b].tolist(),
             "mass": float(m.body_mass[b]), "com": m.body_ipos[b].tolist(), "joint": None}
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                nm = m.joint(j).name
                e["joint"] = {"name": nm, "index": names.index(nm), "axis": m.jnt_axis[j].tolist(),
                              "anchor": m.jnt_pos[j].tolist(),
                              "range": m.jnt_range[j].tolist() if m.jnt_limited[j] else None}
            elif m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                e["free_joint"] = True
        bodies.append(e)

    # rest pose (q = q_default) upright: sole polygons from the lowest mesh vertices, in the foot body frame
    mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
    feet = []
    for fb in FOOT_BODIES:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, fb)
        pts_body = []
        for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            Rg = d.geom_xmat[g].reshape(3, 3); vw = v @ Rg.T + d.geom_xpos[g]
            low = vw[vw[:, 2] < vw[:, 2].min() + 0.0005]
            Rf = d.xmat[b].reshape(3, 3)
            pts_body.append((low - d.xpos[b]) @ Rf)            # world -> foot body frame
        P = np.concatenate(pts_body)
        # hull in the foot frame's plane that is horizontal at rest: project with the world-z axis expressed in foot frame
        Rf = d.xmat[b].reshape(3, 3); zf = Rf.T @ np.array([0, 0, 1.0])
        e1 = np.cross(zf, [1, 0, 0]); e1 = e1 if np.linalg.norm(e1) > 0.1 else np.cross(zf, [0, 1, 0]); e1 /= np.linalg.norm(e1)
        e2 = np.cross(zf, e1)
        uv = np.stack([P @ e1, P @ e2], 1)
        H = hull2d(uv)
        idx = [int(np.argmin(np.linalg.norm(uv - np.array(h), axis=1))) for h in H]
        feet.append({"body": fb, "sole_points_foot_frame": P[idx].tolist(),
                     "sole_up_axis_foot_frame": zf.tolist(), "n_points": len(idx)})

    # golden FK poses
    rng = np.random.default_rng(0)
    lo, hi = np.asarray(env.ctrl_lo), np.asarray(env.ctrl_hi)
    qd0 = env.q_default
    poses = [qd0.copy()]
    for _ in range(a.n - 1):
        poses.append(np.clip(qd0 + rng.uniform(-0.5, 0.5, len(names)) * (hi - lo) * 0.5, lo, hi))
    golden = []
    sole_body = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f["body"]) for f in feet]
    for q in poses:
        mujoco.mj_resetData(m, d)
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        bp = {}
        for e in bodies:
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, e["name"])
            p, qq = to_base(d, base, d.xpos[b], d.xmat[b].reshape(3, 3))
            bp[e["name"]] = {"pos": p.tolist(), "quat_wxyz": qq.tolist()}
        soles = []
        for f, b in zip(feet, sole_body):
            Rf = d.xmat[b].reshape(3, 3)
            soles.append([to_base(d, base, d.xpos[b] + Rf @ np.array(s)).tolist() for s in f["sole_points_foot_frame"]])
        com = to_base(d, base, d.subtree_com[m.body_rootid[base]])
        golden.append({"q": q.tolist(), "bodies": bp, "sole_points_base": soles, "com_base": com.tolist()})

    out = {"format": "johnny-kinematics/1", "xml": a.xml, "base_body": BASE_BODY,
           "joint_names": names, "q_default": qd0.tolist(), "total_mass": float(m.body_subtreemass[m.body_rootid[base]]),
           "convention": "MuJoCo: child = parent * T(pos) * R(quat); hinge rotates about axis through anchor (body frame); "
                         "quat is w,x,y,z. Golden outputs are in the base_link frame.",
           "bodies": bodies, "feet": feet, "golden": golden, "tolerance_m": 1e-6}
    json.dump(out, open(f"{a.out}/kinematics.json", "w"), indent=1)
    print(f"{len(bodies)} bodies, feet sole points {[f['n_points'] for f in feet]}, {len(golden)} golden poses, "
          f"mass {out['total_mass']:.3f} kg")


if __name__ == "__main__":
    main()
