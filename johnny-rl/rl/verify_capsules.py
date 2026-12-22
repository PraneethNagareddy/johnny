"""Numpy reference for johnny-core's SelfCollisionChecker: capsules.json + kinematics.json -> per-link-pair distance.

  python verify_capsules.py exports/collision/capsules.json exports/kinematics/kinematics.json
"""
import json, sys
import numpy as np


def seg_seg_dist(p1, q1, p2, q2):
    """Minimum distance between segments [p1,q1] and [p2,q2] (Ericson, Real-Time Collision Detection 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    eps = 1e-12
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = float(d1 @ r)
        if e <= eps:
            t, s = 0.0, np.clip(-c / a, 0, 1)
        else:
            b = float(d1 @ d2); den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > eps else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, np.clip(-c / a, 0, 1)
            elif t > 1:
                t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def capsule_world(T, c):
    p, R = T[c["link"]]
    return p + R @ np.array(c["p0"]), p + R @ np.array(c["p1"]), c["r"]


def main(cpath, kpath):
    from verify_kinematics import fk
    C, K = json.load(open(cpath)), json.load(open(kpath))
    caps, pairs = C["capsules"], C["pairs"]
    worst = 0.0
    for g in C["golden"]:
        T = fk(K, g["q"]); W = [capsule_world(T, c) for c in caps]
        dist = {}
        for i, j in pairs:
            dd = seg_seg_dist(*W[i][:2], *W[j][:2]) - W[i][2] - W[j][2]
            key = (caps[i]["link"], caps[j]["link"])
            dist[key] = min(dist.get(key, 1.0), dd)
        for p in g["pairs"]:
            worst = max(worst, abs(dist[tuple(p["links"])] - p["capsule_dist"]))
    print(f"capsule distance max|diff| {worst:.2e}")
    print("PASS" if worst < 1e-6 else "FAIL")
    return worst < 1e-6


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:3]) else 1)
