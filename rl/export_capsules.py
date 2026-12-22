"""Capsule self-collision model for johnny-core's SelfCollisionChecker, fitted to the MJCF meshes, plus golden tests.

Links = base_link + the 18 jointed bodies; fixed child bodies (brackets, electronics) are merged into their link.
Each geom's mesh vertices (in the LINK frame) get one conservative capsule (every vertex inside it). Geoms of a link
whose capsules are nearly contained in a bigger one are dropped.

Writes <out>/capsules.json:
  capsules[]: link (body name), p0, p1 (segment ends, link frame, m), r (m)
  pairs[]: [i, j] capsule index pairs to test (different links, links not parent/child or siblings on the same chain
           within 2 joints, and not already overlapping in the rest pose or the square pose)
  margin_m: report a collision when distance < margin
  golden[]: q -> per pair capsule distance (numpy reference) for poses that are near/inside contact, plus the MuJoCo
            mesh-truth minimum distance between the two links (for information: how conservative capsules are)
Reference math (segment-segment distance) and checker: verify_capsules.py.

  ../.mjvenv/bin/python export_capsules.py
"""
import argparse, json, os
import numpy as np
import mujoco
from humanoid_env import PushRecoveryEnv, BASE_BODY
from verify_kinematics import fk
from verify_capsules import seg_seg_dist, capsule_world

XML = "/Users/nagareddy/urdf/with-electronics/johnny_with_electronics/johnny_e1.xml"


def fit_capsule(P):
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    ax = Vt[0]
    t = (P - c) @ ax
    perp = np.linalg.norm((P - c) - np.outer(t, ax), axis=1)
    r = float(perp.max())
    t0, t1 = t.min() + r, t.max() - r
    if t0 > t1:
        t0 = t1 = 0.5 * (t.min() + t.max())
    p0, p1 = c + t0 * ax, c + t1 * ax
    # exact conservative radius: max distance of the vertices to the segment
    d = p1 - p0; L2 = float(d @ d)
    s = np.clip(((P - p0) @ d) / L2, 0, 1) if L2 > 1e-12 else np.zeros(len(P))
    r = float(np.linalg.norm(P - (p0 + np.outer(s, d)), axis=1).max())
    return p0, p1, r


def kmeans_split(P, k, iters=30):
    if k <= 1 or len(P) < 4 * k:
        return [P]
    rng = np.random.default_rng(0)
    C = P[rng.choice(len(P), k, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((P[:, None] - C[None]) ** 2).sum(-1), 1)
        C = np.array([P[lab == i].mean(0) if np.any(lab == i) else C[i] for i in range(k)])
    return [P[lab == i] for i in range(k) if np.sum(lab == i) >= 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default=XML)
    ap.add_argument("--kin", default="exports/kinematics/kinematics.json")
    ap.add_argument("--out", default="exports/collision")
    ap.add_argument("--margin", type=float, default=0.005)
    ap.add_argument("--n", type=int, default=3000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    K = json.load(open(a.kin))
    env = PushRecoveryEnv(a.xml, max_push_bw=0.0, obs_noise=False, randomize=False)
    m, d = env.model, env.data
    qadr = np.asarray(env.qadr)

    def link_of(b):
        while b > 0 and m.body_jntnum[b] == 0 and m.body(b).name != BASE_BODY:
            b = m.body_parentid[b]
        return b

    # vertices of each geom in its LINK frame (rest kinematics)
    mujoco.mj_resetData(m, d); mujoco.mj_kinematics(m, d)
    caps, geoms_of_link = [], {}
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        L = link_of(m.geom_bodyid[g])
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        vw = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        RL, pL = d.xmat[L].reshape(3, 3), d.xpos[L]
        P = (vw - pL) @ RL
        # big parts get several capsules: k-means on the vertices, one conservative capsule per cluster
        ext = float(np.ptp(P, 0).max())
        k = int(np.clip(round(ext / 0.035), 1, 8))
        for P_k in kmeans_split(P, k):
            p0, p1, r = fit_capsule(P_k)
            caps.append({"link": m.body(L).name, "geom": m.geom(g).name or f"geom{g}", "p0": p0.tolist(),
                         "p1": p1.tolist(), "r": r, "_P": P_k})
            geoms_of_link.setdefault(L, []).append(len(caps) - 1)

    # drop capsules (nearly) contained in another capsule of the same link
    keep = []
    for L, idx in geoms_of_link.items():
        idx = sorted(idx, key=lambda i: -caps[i]["r"])
        kept = []
        for i in idx:
            P = caps[i]["_P"]
            inside = False
            for j in kept:
                c = caps[j]; p0, p1 = np.array(c["p0"]), np.array(c["p1"])
                dd = p1 - p0; L2 = float(dd @ dd)
                s = np.clip(((P - p0) @ dd) / L2, 0, 1) if L2 > 1e-12 else np.zeros(len(P))
                if np.linalg.norm(P - (p0 + np.outer(s, dd)), axis=1).max() <= c["r"] + 0.003:
                    inside = True; break
            if not inside:
                kept.append(i)
        keep += kept
    caps = [caps[i] for i in sorted(keep)]
    for c in caps:
        c.pop("_P")

    # link adjacency (exclude links within 2 joints of each other along the tree)
    names = [b["name"] for b in K["bodies"]]
    parent = {b["name"]: b["parent"] for b in K["bodies"]}
    links = sorted({c["link"] for c in caps})
    def link_parent(l):
        p = parent.get(l)
        while p is not None and p not in links:
            p = parent.get(p)
        return p
    def chain(l):
        out = [l]
        while link_parent(out[-1]) is not None:
            out.append(link_parent(out[-1]))
        return out
    def near(l1, l2):
        c1, c2 = chain(l1), chain(l2)
        if l1 in c2[:3] or l2 in c1[:3]:
            return True
        return False

    def cap_dists(q):
        T = fk(K, q)
        W = [capsule_world(T, c) for c in caps]
        return W

    q_rest = np.array(K["q_default"])
    square = q_rest.copy()
    J = K["joint_names"].index
    for s in ("left", "right"):     # square pose in MJCF coords (owner, 2026-12-20)
        square[J(f"{s}-hip-pitch")] = np.radians(5); square[J(f"{s}-knee")] = np.radians(-30)
        square[J(f"{s}-ankle-pitch")] = np.radians(25)
    pairs = []
    Wr, Ws = cap_dists(q_rest), cap_dists(square)
    for i in range(len(caps)):
        for j in range(i + 1, len(caps)):
            li, lj = caps[i]["link"], caps[j]["link"]
            if li == lj or near(li, lj):
                continue
            dr = seg_seg_dist(*Wr[i][:2], *Wr[j][:2]) - Wr[i][2] - Wr[j][2]
            ds = seg_seg_dist(*Ws[i][:2], *Ws[j][:2]) - Ws[i][2] - Ws[j][2]
            if min(dr, ds) < a.margin:
                continue
            pairs.append([i, j])

    # golden: random poses within ctrl range + the posture dataset's real policy poses
    rng = np.random.default_rng(1)
    lo, hi = np.asarray(env.ctrl_lo), np.asarray(env.ctrl_hi)
    poses = [q_rest, square] + [np.clip(q_rest + rng.uniform(-1, 1, 18) * (hi - lo) * 0.35, lo, hi) for _ in range(a.n)]
    try:
        import csv
        with open("exports/posture/posture.csv") as f:
            rows = list(csv.reader(f)); hdr = rows[0]; qi = [hdr.index(f"q_{n}") for n in K["joint_names"]]
        policy_q = [np.array([float(r[k]) for k in qi]) for r in rows[1::10] if r[2] in ("Standing", "Walking", "Squatting", "OneLeg")]
    except FileNotFoundError:
        policy_q = []

    lid = {l: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, l) for l in links}
    link_geoms = {l: [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and link_of(m.geom_bodyid[g]) == lid[l]] for l in links}
    link_pairs = sorted({(caps[i]["link"], caps[j]["link"]) for i, j in pairs})

    def mesh_dist(l1, l2, dmax=0.05):
        best = dmax
        for g1 in link_geoms[l1]:
            for g2 in link_geoms[l2]:
                best = min(best, mujoco.mj_geomDistance(m, d, g1, g2, dmax, None))
        return best

    golden, stats = [], {"random": [0, 0, 0, 0], "policy": [0, 0, 0, 0]}   # tp, fp, fn, tn (link-pair level)
    for kind, Q in (("random", poses), ("policy", policy_q)):
        for q in Q:
            W = cap_dists(q)
            dist = {}
            for i, j in pairs:
                dd = seg_seg_dist(*W[i][:2], *W[j][:2]) - W[i][2] - W[j][2]
                key = (caps[i]["link"], caps[j]["link"])
                dist[key] = min(dist.get(key, 1.0), dd)
            mujoco.mj_resetData(m, d); d.qpos[qadr] = q; mujoco.mj_kinematics(m, d)
            row = {"q": q.tolist(), "kind": kind, "pairs": []}
            for key in link_pairs:
                cd = dist[key]; md = mesh_dist(*key)
                hit_c, hit_m = cd < a.margin, md < 0.0
                s = stats[kind]
                s[0 if hit_c and hit_m else 1 if hit_c else 2 if hit_m else 3] += 1
                if cd < 0.02:
                    row["pairs"].append({"links": list(key), "capsule_dist": cd, "mesh_dist": md})
            if kind == "policy" or row["pairs"] or len(golden) < 50:
                golden.append(row)
    out = {"format": "johnny-capsules/1", "xml": a.xml, "kinematics": a.kin, "margin_m": a.margin,
           "capsules": caps, "pairs": pairs, "n_link_pairs": len(link_pairs),
           "stats_link_pair_level": {k: dict(zip(["capsule_hit_mesh_hit", "capsule_hit_only (false alarm)",
                                                  "mesh_hit_only (MISSED)", "both_clear"], v)) for k, v in stats.items()},
           "golden": golden,
           "golden_note": "capsule_dist = min over capsule pairs of the two links (numpy reference, tolerance 1e-6); "
                          "mesh_dist = MuJoCo mj_geomDistance on the real meshes (info only, capped at 0.05 m). Pairs "
                          "listed only when capsule_dist < 0.02 m."}
    json.dump(out, open(f"{a.out}/capsules.json", "w"), indent=1)
    print(f"{len(caps)} capsules on {len(links)} links, {len(pairs)} capsule pairs / {len(link_pairs)} link pairs, "
          f"{len(golden)} golden poses")
    print(json.dumps(out["stats_link_pair_level"], indent=1))


if __name__ == "__main__":
    main()
