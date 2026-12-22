"""Turn a raw CAD export (acdc4robot MJCF: bodies + inertias only) into a simulation-ready Johnny model.

    python build_sim_model.py [--cad <export.xml>] [--template <descriptor2.xml>] [--out johnny_e1.xml]

The CAD export has the real geometry and masses but nothing a simulator needs: no floor, no free joint, no actuators,
no IMU site/sensors, collisions switched off on every geom and a 2 ms timestep. descriptor2.xml has all of that and
every policy so far was tuned on it, so we copy the "sim shell" from descriptor2 onto the new bodies:

  * <default> (contype/conaffinity 1, condim 3, friction 0.8), <option> (5 ms timestep -> same substeps as before),
    <visual>, <sensor> (accel + gyro) and <actuator> (18 position servos, kp 17, ±3 N m) - copied verbatim
  * floor + light, and a free joint on base_link
  * imu_site moved to the real IMU (ICM-45686 body COM)
  * collisions: structural parts + battery pack collide (pack hangs ~25 mm below the torso shell, between the hips);
    the electronics INSIDE the shell (Pi, BMS, boards, connectors, IMU) are visual only - they cannot touch anything
    and mesh collision is the expensive part of a step.

Kinematics are untouched. The output is written NEXT TO the CAD export so mesh paths resolve; the export is not
modified. Prints mass/COM so the change vs descriptor2 is visible.
"""
import argparse, copy, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, mujoco

CAD = "/Users/nagareddy/urdf/with-electronics/johnny_with_electronics/johnny_with_electronics.xml"
TEMPLATE = "/Users/nagareddy/CLionProjects/johnny-sim/descriptor2-com-adjusted/descriptor2.xml"
IMU_BODY = "IMU-ICM-45686_1"
# electronics welded inside the torso shell -> visual only
NO_COLLIDE = ("BMS_HOLDER", "Daly_Smart_BMS", "Raspberry-Pi", "fe_urt", "xt60", "XT60", "perfboard",
              "servo_hub", "IMU-", "mg2d10")

p = argparse.ArgumentParser()
p.add_argument("--cad", default=CAD); p.add_argument("--template", default=TEMPLATE)
p.add_argument("--out", default="johnny_e1.xml")
p.add_argument("--knee-max", type=float, default=None,
               help="knee flexion limit (rad) for joint range AND servo ctrlrange. The CAD/descriptor2 value 1.5708 was arbitrary;"
                    " the knee servo meets the ankle-pitch bracket at ~1.75 rad (mesh check), so 1.70 leaves ~1 mm")
a = p.parse_args()

cad, tpl = ET.parse(a.cad).getroot(), ET.parse(a.template).getroot()
cad.set("model", Path(a.out).stem)

# -- sim shell from the template: default/option/visual first, sensors/actuators last
for tag in ("option", "default", "visual"):
    old = cad.find(tag)
    if old is not None: cad.remove(old)
for i, tag in enumerate(("default", "option", "visual")):
    cad.insert(i if tag == "default" else i + 1, copy.deepcopy(tpl.find(tag)))   # compiler stays at index 1
for tag in ("sensor", "actuator"):
    cad.append(copy.deepcopy(tpl.find(tag)))

world = cad.find("worldbody")
base = world.find("body[@name='base_link']")
for k, el in enumerate([e for e in tpl.find("worldbody") if e.tag in ("light", "geom")]):
    world.insert(k, copy.deepcopy(el))                                   # light + floor
base.insert(0, ET.Element("joint", type="free"))

# -- collisions: drop the exporter's contype=0/conaffinity=0 so the template default applies, except inside electronics
n_col = n_vis = 0
for body in cad.iter("body"):
    for g in body.findall("geom"):
        if any(k in body.get("name", "") for k in NO_COLLIDE):
            g.set("contype", "0"); g.set("conaffinity", "0"); n_vis += 1
        else:
            g.attrib.pop("contype", None); g.attrib.pop("conaffinity", None); n_col += 1

# -- IMU site at the real IMU (bodies all sit at the CAD origin, so its inertial pos is the CAD-frame position)
imu_pos = cad.find(f".//body[@name='{IMU_BODY}']/inertial").get("pos")
tpl_site = tpl.find(".//site[@name='imu_site']")
base.insert(3, ET.Element("site", name="imu_site", pos=imu_pos, size=tpl_site.get("size", "0.005")))

if a.knee_max is not None:
    for side in ("left", "right"):
        j = cad.find(f".//joint[@name='{side}-knee']"); lo = j.get("range").split()[0]; j.set("range", f"{lo} {a.knee_max}")
        act = cad.find(f".//actuator/position[@joint='{side}-knee']"); lo = act.get("ctrlrange").split()[0]; act.set("ctrlrange", f"{lo} {a.knee_max}")

out = Path(a.cad).with_name(a.out)
ET.indent(cad, space="    ")
ET.ElementTree(cad).write(out, encoding="unicode")

# -- report
def summary(path):
    m = mujoco.MjModel.from_xml_path(str(path)); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    b = m.body("base_link").id
    return m, m.body_subtreemass[b], d.subtree_com[b].copy()
m0, M0, c0 = summary(a.template); m1, M1, c1 = summary(out)
print(f"wrote {out}\n  nu {m1.nu} njnt {m1.njnt} geoms: {n_col} colliding, {n_vis} visual-only, dt {m1.opt.timestep}")
print(f"  mass {M0:.3f} -> {M1:.3f} kg   COM shift (mm, x=right->left, y=+back, z=up): {((c1 - c0) * 1000).round(1)}")
assert [m0.actuator(i).name for i in range(m0.nu)] == [m1.actuator(i).name for i in range(m1.nu)]
knee = [m1.joint(f"{sd}-knee").id for sd in ("left", "right")]
print("  knee range", m1.jnt_range[knee[0]], "ctrlrange", m1.actuator_ctrlrange[[i for i in range(m1.nu) if m1.actuator_trnid[i, 0] == knee[0]][0]])
other = [j for j in range(m1.njnt) if j not in knee]
assert np.allclose(m0.jnt_range[other], m1.jnt_range[other], atol=1e-5) and np.allclose(m0.jnt_axis, m1.jnt_axis, atol=1e-3)
print("  actuators, joint axes and all non-knee ranges match the template")
