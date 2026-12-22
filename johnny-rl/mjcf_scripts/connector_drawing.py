"""Dimensioned drawing of the magnetic charging connector (mg2d10_f) from the exported CAD mesh.

    ../.mjvenv/bin/python connector_drawing.py [--out connector_mg2d10_f.png]
Front view = the mating face (looking at Johnny's back), side view = profile. All values measured from the STL (mm).
"""
import argparse, struct, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'rl'))
from repo_paths import DESIGN

STL = str(DESIGN / "meshes" / "mg2d10_f_1.stl")


def load(p):
    b = open(p, "rb").read()
    if b[:5] == b"solid" and b"facet" in b[:300]:
        v = np.array([list(map(float, l.split()[1:4])) for l in b.decode().splitlines() if l.strip().startswith("vertex")])
        return v.reshape(-1, 3, 3)
    n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return a["v"].reshape(-1, 3, 3).astype(float)


def components(T):
    V, inv = np.unique(np.round(T.reshape(-1, 3), 4), axis=0, return_inverse=True); inv = inv.reshape(-1, 3)
    par = list(range(len(V)))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b, c in inv:
        ra = f(a); par[f(b)] = ra; par[f(c)] = ra
    r = np.array([f(i) for i in range(len(V))]); out = {}
    for t, tri in enumerate(inv):
        out.setdefault(r[tri[0]], []).append(t)
    return [T[ix] for ix in out.values()]


def dim(ax, p0, p1, off, text, horiz, fs=9, color="#1f4e8c"):
    """Dimension line between p0 and p1 (in drawing coords), offset perpendicular by off."""
    (x0, y0), (x1, y1) = p0, p1
    if horiz:
        y = y0 + off
        ax.plot([x0, x0], [y0, y], color=color, lw=0.6); ax.plot([x1, x1], [y1, y], color=color, lw=0.6)
        ax.annotate("", (x0, y), (x1, y), arrowprops=dict(arrowstyle="<->", color=color, lw=0.9, shrinkA=0, shrinkB=0))
        ax.text((x0 + x1) / 2, y + (0.35 if off > 0 else -0.35), text, ha="center", va="bottom" if off > 0 else "top", fontsize=fs, color=color)
    else:
        x = x0 + off
        ax.plot([x0, x], [y0, y0], color=color, lw=0.6); ax.plot([x1, x], [y1, y1], color=color, lw=0.6)
        ax.annotate("", (x, y0), (x, y1), arrowprops=dict(arrowstyle="<->", color=color, lw=0.9, shrinkA=0, shrinkB=0))
        ax.text(x + (0.35 if off > 0 else -0.35), (y0 + y1) / 2, text, ha="left" if off > 0 else "right", va="center", fontsize=fs, color=color, rotation=0)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", default="connector_mg2d10_f.png"); a = p.parse_args()
    T = load(STL); v = T.reshape(-1, 3)
    c = np.array([(v[:, 0].min() + v[:, 0].max()) / 2, 0, (v[:, 2].min() + v[:, 2].max()) / 2])
    parts = sorted(components(T), key=lambda t: -np.ptp(t.reshape(-1, 3), 0).prod())
    housing, rest = parts[0], parts[1:]
    face_y = v[:, 1].max(); back_y = v[:, 1].min()
    W, H, D = np.ptp(v[:, 0]), np.ptp(v[:, 2]), np.ptp(v[:, 1])
    big = [t for t in rest if np.ptp(t.reshape(-1, 3)[:, 0]) > 2]; pads = [t for t in rest if np.ptp(t.reshape(-1, 3)[:, 0]) <= 2]
    box = lambda t: (t.reshape(-1, 3) - c)      # centred coordinates

    fig, (axF, axS) = plt.subplots(1, 2, figsize=(9.5, 11), gridspec_kw=dict(width_ratios=[1.35, 1]))
    # ---------------- front view (x horizontal, z vertical): mating face
    axF.add_collection(PatchCollection([Polygon(box(t)[:, [0, 2]]) for t in housing], facecolor="#d9d9d9", edgecolor="none"))
    for t in big:
        axF.add_collection(PatchCollection([Polygon(box(tt)[:, [0, 2]]) for tt in t], facecolor="#8a8a8a", edgecolor="none"))
    for t in pads:
        axF.add_collection(PatchCollection([Polygon(box(tt)[:, [0, 2]]) for tt in t], facecolor="#c8962e", edgecolor="none"))
    hw, hh = W / 2, H / 2
    axF.plot([-hw, hw, hw, -hw, -hw], [-hh, -hh, hh, hh, -hh], color="k", lw=0.8)
    dim(axF, (-hw, -hh), (hw, -hh), -2.2, f"{W:.1f}", True)
    dim(axF, (hw, -hh), (hw, hh), 7.0, f"{H:.1f}", False)
    # end features (magnets / alignment)
    bb = [(box(t)[:, 0].min(), box(t)[:, 0].max(), box(t)[:, 2].min(), box(t)[:, 2].max()) for t in big]
    bb.sort(key=lambda r: -r[2]); top, bot = bb[0], bb[-1]
    dim(axF, (top[0], top[3]), (top[1], top[3]), 2.6, f"{top[1] - top[0]:.1f}", True)
    dim(axF, (top[0], top[2]), (top[0], top[3]), -2.8, f"{top[3] - top[2]:.1f}", False)
    zt, zb = (top[2] + top[3]) / 2, (bot[2] + bot[3]) / 2
    dim(axF, (hw, zb), (hw, zt), 3.0, f"{zt - zb:.1f}\nc-c", False)
    dim(axF, (hw, top[3]), (hw, hh), 3.0, f"{hh - top[3]:.1f}", False, fs=8)
    # pads
    pb = np.array([(box(t)[:, 0].mean(), box(t)[:, 2].mean()) for t in pads])
    pw = np.ptp(box(pads[0])[:, 0]); ph = np.ptp(box(pads[0])[:, 2])
    xs, zs = np.unique(np.round(pb[:, 0] * 2) / 2), np.unique(np.round(pb[:, 1] * 2) / 2)   # cluster to 0.5 mm
    px, pz = np.diff(xs).mean(), np.diff(zs).mean()
    dim(axF, (xs[0], zs[-1] + ph / 2), (xs[1], zs[-1] + ph / 2), 1.4, f"{px:.1f}", True, fs=8, color="#9a6b00")
    dim(axF, (xs[0] - pw / 2, zs[-2]), (xs[0] - pw / 2, zs[-1]), -1.6, f"{pz:.1f}", False, fs=8, color="#9a6b00")
    axF.annotate(f"8 contact pads\n{pw:.1f} × {ph:.1f}\n2 × 4 grid, {px:.1f} pitch\n(centred)",
                 (xs[0] - pw / 2, zs[0]), (-15, -9), fontsize=8, color="#9a6b00", arrowprops=dict(arrowstyle="-", color="#9a6b00", lw=0.6))
    axF.annotate(f"end features (magnets?)\n{top[1] - top[0]:.1f} × {top[3] - top[2]:.1f}", (top[0], zt), (-15.5, 12), fontsize=8, color="#555",
                 arrowprops=dict(arrowstyle="-", color="#555", lw=0.6))
    # mounting holes (through the flange ears) and the raised mating face
    hp = housing.reshape(-1, 3) - c
    q = hp[(hp[:, 2] > H / 2 - 6) & (np.abs(hp[:, 0]) < 1.5) & (hp[:, 2] < H / 2 - 0.2)]
    hz = (q[:, 2].min() + q[:, 2].max()) / 2; hd = q[:, 2].max() - q[:, 2].min()
    dim(axF, (-hw, -hz), (-hw, hz), -6.0, f"{2 * hz:.1f}\nholes\nc-c", False)
    axF.annotate(f"2 × Ø{hd:.1f} mounting holes", (hd / 2 * 0.7, hz + hd / 2 * 0.7), (2.5, hh + 2.6), fontsize=8, color="#1f4e8c",
                 arrowprops=dict(arrowstyle="-", color="#1f4e8c", lw=0.6))
    axF.annotate(f"2 × Ø{hd:.1f}", (hd / 2 * 0.7, -hz - hd / 2 * 0.7), (2.5, -hh - 3.2), fontsize=8, color="#1f4e8c",
                 arrowprops=dict(arrowstyle="-", color="#1f4e8c", lw=0.6))
    axF.axhline(0, color="#aaa", lw=0.5, ls="-."); axF.axvline(0, color="#aaa", lw=0.5, ls="-.")
    axF.set_title("FRONT — mating face (looking at Johnny's back)", fontsize=10)
    axF.set_xlim(-16, 13); axF.set_ylim(-hh - 6, hh + 6); axF.set_aspect("equal"); axF.axis("off")
    axF.text(-15.5, hh + 3.8, "↑ up (toward head)", fontsize=8, color="#666")

    # ---------------- side view (y horizontal = depth, z vertical)
    for t in parts:
        col = "#d9d9d9" if t is housing else ("#8a8a8a" if any(t is b for b in big) else "#c8962e")
        axS.add_collection(PatchCollection([Polygon(np.c_[tt[:, 1] - face_y, tt[:, 2] - c[2]]) for tt in t], facecolor=col, edgecolor="none"))
    hy0, hy1 = housing.reshape(-1, 3)[:, 1].min() - face_y, housing.reshape(-1, 3)[:, 1].max() - face_y
    axS.plot([hy0, hy1, hy1, hy0, hy0], [-hh, -hh, hh, hh, -hh], color="k", lw=0.8)
    dim(axS, (back_y - face_y, -hh), (0, -hh), -2.2, f"{D:.1f}", True)
    sp = housing.reshape(-1, 3); fz = sp[np.abs(sp[:, 1] - face_y) < 0.01][:, 2] - c[2]       # raised mating face
    step = sorted(set(np.round(sp[:, 1] - face_y, 2)))[1]                                      # flange front surface
    dim(axS, (back_y - face_y, hh), (step, hh), 1.6, f"{step - (back_y - face_y):.1f}\nflange", True, fs=8)
    dim(axS, (step, fz.max()), (0, fz.max()), 1.6, f"{-step:.1f}", True, fs=8)
    dim(axS, (0, fz.min()), (0, fz.max()), 5.0, f"{np.ptp(fz):.1f}\nraised\nface", False, fs=8)
    axS.annotate("mating face\n(flush with the back plate)", (0, hh * 0.15), (2.2, hh * 0.15), fontsize=8, va="center",
                 arrowprops=dict(arrowstyle="->", color="#333", lw=0.6))
    axS.text(back_y - face_y, -hh - 5.2, "← into the robot", fontsize=8, color="#666")
    axS.set_title("SIDE — profile", fontsize=10)
    axS.set_xlim(-9, 9); axS.set_ylim(-hh - 6, hh + 6); axS.set_aspect("equal"); axS.axis("off")

    fig.suptitle("Johnny magnetic charging connector — mg2d10_f (robot side)\nall dimensions in mm, measured from the CAD export",
                 fontsize=12, y=0.985)
    fig.text(0.5, 0.025, "Mounted on the centreline of Johnny's back, long side vertical. Connector centre above floor: "
             "261 (CAD, straight legs) · ~243 (standing in sim) · ~56 (seated — docking pose)",
             ha="center", fontsize=8.5, color="#333")
    fig.savefig(a.out, dpi=170, bbox_inches="tight", facecolor="white"); print("wrote", a.out)
    print(f"housing {W:.2f} x {H:.2f} x {D:.2f}; features {top[1]-top[0]:.2f} x {top[3]-top[2]:.2f} at +/-{zt:.2f}; "
          f"pads {pw:.2f} x {ph:.2f}, pitch {px:.2f} x {pz:.2f}, cols {xs}, rows {zs}")


if __name__ == "__main__":
    main()
