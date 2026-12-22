"""Collision-only MJCF for johnny-core's SelfCollisionChecker (MuJoCo geometry only: mj_kinematics + mj_collision,
never mj_step), plus golden tests. Capsules were tried first (export_capsules.py) and were too coarse: Johnny's arms
hang within millimetres of the hip brackets and the feet pass 1.5 mm apart, so capsules either missed contacts or
flagged most normal walking poses.

Writes <out>/:
  johnny_collision.xml : johnny_e1 with the floor removed, meshdir relative to the file (-> johnny-design), and <exclude> body pairs for
                         (a) bodies on the same link (welded brackets/electronics), (b) links within 2 joints of each
                         other, (c) pairs already touching in the rest or the square pose.
  collision_golden.json: link names per body, and poses q -> colliding link pairs + MuJoCo contact depth, and
                         mj_geomDistance per close link pair. Includes random poses and real policy poses.

  ../.mjvenv/bin/python export_collision_model.py
"""
import argparse, csv, json, os, time
import numpy as np
import mujoco
from humanoid_env import PushRecoveryEnv, BASE_BODY
from repo_paths import E1_XML

XML = E1_XML


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default=XML)
    ap.add_argument("--out", default="exports/collision")
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env = PushRecoveryEnv(a.xml, max_push_bw=0.0, obs_noise=False, randomize=False)
    qadr = np.asarray(env.qadr); names = list(env.joint_names)
    lo, hi, qd = np.asarray(env.ctrl_lo), np.asarray(env.ctrl_hi), env.q_default

    spec = mujoco.MjSpec.from_file(a.xml)
    spec.meshdir = os.path.join(os.path.dirname(a.xml), spec.meshdir or "")
    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(g)
    m = spec.compile(); d = mujoco.MjData(m)

    def link_of(b):
        while b > 0 and m.body_jntnum[b] == 0 and m.body(b).name != BASE_BODY:
            b = m.body_parentid[b]
        return b
    link = {b: link_of(b) for b in range(1, m.nbody)}
    links = sorted(set(link.values()))
    def lparent(l):
        p = m.body_parentid[l]
        while p > 0 and p not in links:
            p = m.body_parentid[p]
        return p if p in links else None
    def chain(l):
        out = [l]
        while lparent(out[-1]) is not None:
            out.append(lparent(out[-1]))
        return out
    def near(l1, l2):
        return l1 == l2 or l1 in chain(l2)[:3] or l2 in chain(l1)[:3]

    square = qd.copy(); J = names.index
    for s in ("left", "right"):
        square[J(f"{s}-hip-pitch")] = np.radians(5); square[J(f"{s}-knee")] = np.radians(-30)
        square[J(f"{s}-ankle-pitch")] = np.radians(25)
    pre = set()
    for q in (qd, square):
        d.qpos[:] = m.qpos0; d.qpos[qadr] = q; mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d)
        for c in d.contact[:d.ncon]:
            pre.add(tuple(sorted((link[m.geom_bodyid[c.geom1]], link[m.geom_bodyid[c.geom2]]))))

    bodies = list(range(1, m.nbody))
    excl = []
    for i, b1 in enumerate(bodies):
        for b2 in bodies[i + 1:]:
            l1, l2 = link[b1], link[b2]
            if near(l1, l2) or tuple(sorted((l1, l2))) in pre:
                excl.append((b1, b2))
    for b1, b2 in excl:
        e = spec.add_exclude(); e.bodyname1 = m.body(b1).name; e.bodyname2 = m.body(b2).name
    m = spec.compile(); d = mujoco.MjData(m)
    xml_out = os.path.join(os.path.abspath(a.out), "johnny_collision.xml")
    # meshdir relative to the output file, so the repo works wherever it is checked out
    spec.meshdir = os.path.relpath(spec.meshdir, os.path.dirname(xml_out)) + "/"
    open(xml_out, "w").write(spec.to_xml())
    m = mujoco.MjModel.from_xml_path(xml_out); d = mujoco.MjData(m)
    qadr2 = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names])
    lname = {b: m.body(link_of(b)).name for b in range(1, m.nbody)}

    def check(q):
        d.qpos[:] = m.qpos0; d.qpos[qadr2] = q
        mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d)
        hits = {}
        for c in d.contact[:d.ncon]:
            k = tuple(sorted((lname[m.geom_bodyid[c.geom1]], lname[m.geom_bodyid[c.geom2]])))
            hits[k] = min(hits.get(k, 0.0), float(c.dist))
        return hits

    rng = np.random.default_rng(2)
    rand = [np.clip(qd + rng.uniform(-1, 1, 18) * (hi - lo) * 0.35, lo, hi) for _ in range(a.n)]
    pol, plab = [], []
    if os.path.exists("exports/posture/posture.csv"):
        rows = list(csv.reader(open("exports/posture/posture.csv"))); hdr = rows[0]
        qi = [hdr.index(f"q_{n}") for n in names]
        for r in rows[1::5]:
            pol.append(np.array([float(r[k]) for k in qi])); plab.append(r[2])
    t = time.perf_counter()
    for q in rand[:500]:
        check(q)
    us = (time.perf_counter() - t) / 500 * 1e6
    golden, pstats = [], {}
    for q in [qd, square] + rand:
        golden.append({"kind": "random", "q": q.tolist(), "hits": [[*k, v] for k, v in sorted(check(q).items())]})
    for q, lab in zip(pol, plab):
        h = check(q)
        s = pstats.setdefault(lab, {"poses": 0, "with_hit": 0, "pairs": {}})
        s["poses"] += 1; s["with_hit"] += bool(h)
        for k, v in h.items():
            key = " | ".join(k); p = s["pairs"].setdefault(key, [0, 0.0]); p[0] += 1; p[1] = min(p[1], round(v, 4))
        golden.append({"kind": "policy", "label": lab, "q": q.tolist(), "hits": [[*k, v] for k, v in sorted(h.items())]})
    nhit = sum(bool(g["hits"]) for g in golden if g["kind"] == "random")
    out = {"format": "johnny-collision/1", "model": xml_out, "joint_names": names,
           "usage": "load johnny_collision.xml; set qpos of the 18 joints (by name) = target q, base at qpos0; "
                    "mj_kinematics + mj_collision; any contact = self-collision (dist < 0 = penetration depth). "
                    "Never call mj_step.",
           "n_exclude_body_pairs": len(excl), "mac_us_per_check": round(us, 1),
           "random_poses_with_hit": f"{nhit}/{len(rand) + 2}",
           "policy_pose_stats": pstats, "golden": golden}
    json.dump(out, open(f"{a.out}/collision_golden.json", "w"))
    print(f"excludes {len(excl)}, {us:.0f} us/check on this Mac, random poses with a hit {nhit}/{len(rand) + 2}")
    print(json.dumps(pstats, indent=1))


if __name__ == "__main__":
    main()
