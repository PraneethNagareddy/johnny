"""Add the onboard electronics (Pi, buck converter, IMU, bus adapters, wiring) to the MJCF as rigid boxes on the torso.

    python add_electronics.py [--parts electronics.json] [--xml <descriptor2.xml>] [--out descriptor3.xml]

Reads the part list (mass, box size, position in the CAD frame) from electronics.json, welds one body per part to
base_link with an explicit box inertia (the MJCF uses inertiafromgeom="false", so geom masses would be ignored), moves
the imu_site to the IMU position, and writes the new model NEXT TO the original XML so the mesh paths still resolve.
The original descriptor2.xml is never modified. Prints the mass / COM change so you can see what retraining has to absorb.
Train or evaluate on the new model with --xml <out> (configs record xml_path, so old runs keep using descriptor2).
"""
import json, argparse, numpy as np, mujoco
from pathlib import Path
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'rl'))
from repo_paths import D2_XML

XML = D2_XML
p = argparse.ArgumentParser()
p.add_argument("--parts", default=str(Path(__file__).with_name("electronics.json")))
p.add_argument("--xml", default=XML); p.add_argument("--out", default="descriptor3.xml")
a = p.parse_args()
cfg = json.load(open(a.parts))


def box_inertia(m, s):                   # solid box, full side lengths s
    x, y, z = s
    return [m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12]


spec = mujoco.MjSpec.from_file(a.xml)
base = spec.body("base_link")
parts = cfg["parts"] + [dict(cfg["imu"], collide=False)]
for prt in parts:
    b = base.add_body(name=prt["name"], pos=prt["pos"])
    b.explicitinertial = True
    b.mass, b.ipos, b.inertia = prt["mass"], [0, 0, 0], box_inertia(prt["mass"], prt["size"])
    g = b.add_geom(name=prt["name"] + "_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[s / 2 for s in prt["size"]],
                   rgba=[0.1, 0.5, 0.2, 1] if prt["collide"] else [0.6, 0.6, 0.6, 0.4], group=2)
    if not prt["collide"]:
        g.contype = g.conaffinity = 0
spec.site("imu_site").pos = cfg["imu"]["pos"]

out = Path(a.xml).with_name(a.out)
out.write_text(spec.to_xml())

# ---- report: mass and standing-pose COM, old vs new ----
def stats(path):
    m = mujoco.MjModel.from_xml_path(str(path)); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    b = m.body("base_link").id
    return m.body_subtreemass[b], d.subtree_com[b].copy()

m0, c0 = stats(a.xml); m1, c1 = stats(out)
print(f"wrote {out}")
print(f"mass {m0:.3f} -> {m1:.3f} kg (+{1000 * (m1 - m0):.0f} g, +{100 * (m1 / m0 - 1):.1f}%)")
print(f"COM shift (mm): left/right {1000 * (c1[0] - c0[0]):+.1f}, back(+)/front(-) {1000 * (c1[1] - c0[1]):+.1f}, up {1000 * (c1[2] - c0[2]):+.1f}")
