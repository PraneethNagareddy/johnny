"""Numpy-only FK from kinematics.json (no MuJoCo) -> checks the golden poses. Reference for the C++ port."""
import json, sys
import numpy as np


def qmat(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def axis_angle(ax, t):
    ax = np.asarray(ax) / np.linalg.norm(ax); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def fk(K, q):
    """Return {body: (p, R)} in the base_link frame."""
    out = {K["base_body"]: (np.zeros(3), np.eye(3))}
    by_name = {b["name"]: b for b in K["bodies"]}
    def get(name):
        if name in out:
            return out[name]
        b = by_name[name]
        pp, Rp = get(b["parent"])
        p, R = pp + Rp @ np.array(b["pos"]), Rp @ qmat(b["quat_wxyz"])
        j = b["joint"]
        if j:   # rotate about axis through anchor: x -> anchor + Rj (x - anchor), in the body frame
            Rj = axis_angle(j["axis"], q[j["index"]]); an = np.array(j["anchor"])
            p, R = p + R @ (an - Rj @ an), R @ Rj
        out[name] = (p, R)
        return out[name]
    for b in K["bodies"]:
        if b["name"] != K["base_body"] and b["parent"] is not None:
            try:
                get(b["name"])
            except KeyError:
                pass   # bodies above base_link (root chain) are not needed
    return out


def main(path):
    K = json.load(open(path))
    worst_p = worst_s = worst_c = 0.0
    for g in K["golden"]:
        T = fk(K, g["q"])
        for name, v in g["bodies"].items():
            if name in T:
                worst_p = max(worst_p, float(np.abs(T[name][0] - v["pos"]).max()))
        for f, pts in zip(K["feet"], g["sole_points_base"]):
            p, R = T[f["body"]]
            for s, ref in zip(f["sole_points_foot_frame"], pts):
                worst_s = max(worst_s, float(np.abs(p + R @ np.array(s) - ref).max()))
        num = sum(b["mass"] * (T[b["name"]][0] + T[b["name"]][1] @ np.array(b["com"])) for b in K["bodies"] if b["name"] in T)
        mt = sum(b["mass"] for b in K["bodies"] if b["name"] in T)
        worst_c = max(worst_c, float(np.abs(num / mt - g["com_base"]).max()))
    print(f"body pos {worst_p:.2e} m, sole pts {worst_s:.2e} m, COM {worst_c:.2e} m")
    ok = max(worst_p, worst_s, worst_c) < K["tolerance_m"]
    print("PASS" if ok else "FAIL"); return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
