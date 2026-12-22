"""Model variant with the 3D-printed parts lighter than CAD (PLA at partial infill). Run from rl/:
    python print_mass_variant.py --scale 0.55 [--out johnny_e1_print55.xml]
Scales mass AND inertia of the printed bodies by --scale, keeping each part's COM (walls/top/bottom shells carry most
of a thin printed part's mass, so the COM stays roughly where the solid part's is). Everything else is unchanged.
The file is written next to johnny_e1.xml so the mesh paths resolve."""
import argparse, xml.etree.ElementTree as ET
from pathlib import Path
import mujoco
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'rl'))
from repo_paths import E1_XML
E1 = Path(E1_XML)
PRINTED = ("base_link", "Battery_Holder_1", "BMS_HOLDER_1", "left_foot_1", "right_foot_1")
p = argparse.ArgumentParser(); p.add_argument("--scale", type=float, required=True); p.add_argument("--out", default=None)
a = p.parse_args()
root = ET.parse(E1).getroot()
for b in root.iter("body"):
    if b.get("name") in PRINTED:
        inn = b.find("inertial")
        inn.set("mass", f"{float(inn.get('mass')) * a.scale:.6g}")
        for k in ("diaginertia", "fullinertia"):
            if inn.get(k):
                inn.set(k, " ".join(f"{float(v) * a.scale:.6g}" for v in inn.get(k).split()))
out = E1.with_name(a.out or f"johnny_e1_print{int(round(a.scale * 100))}.xml")
ET.ElementTree(root).write(out, encoding="unicode")
m0 = mujoco.MjModel.from_xml_path(str(E1)); m1 = mujoco.MjModel.from_xml_path(str(out))
d0, d1 = mujoco.MjData(m0), mujoco.MjData(m1); mujoco.mj_forward(m0, d0); mujoco.mj_forward(m1, d1)
print(f"wrote {out}: mass {m0.body_subtreemass[1]:.3f} -> {m1.body_subtreemass[1]:.3f} kg, "
      f"COM shift (mm, x/y/z) {((d1.subtree_com[1] - d0.subtree_com[1]) * 1000).round(1)}")
