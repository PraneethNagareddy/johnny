"""Mass homotopy descriptor2-like (alpha=0) -> johnny_e1 (alpha=1), same e1 geometry throughout.
alpha=0: new electronics massless, feet 275.5 g, the 3 removed front cells (descriptor2 positions) present as
massive visual-free bodies. alpha=1: exactly johnny_e1."""
import sys, xml.etree.ElementTree as ET
E1 = "/Users/nagareddy/urdf/with-electronics/johnny_with_electronics/johnny_e1.xml"
ELEC = ("Battery_Holder", "BMS_HOLDER", "Daly_Smart_BMS", "Raspberry-Pi", "fe_urt", "xt60", "XT60", "perfboard", "servo_hub", "IMU-", "mg2d10")
D2 = ET.parse("/Users/nagareddy/CLionProjects/johnny-sim/descriptor2-com-adjusted/descriptor2.xml").getroot()
FRONT = [(float(b.find("inertial").get("mass")), b.find("inertial").get("pos")) for b in D2.iter("body") if b.get("name", "").startswith("Battery_21700")]
assert len(FRONT) == 6
CELL_I = "3.826e-06 2.98e-05 2.98e-05 0 0 0"
out = sys.argv[1]
for a in [float(x) for x in sys.argv[2:]]:
    r = ET.parse(E1).getroot()
    r.find("compiler").set("meshdir", "/Users/nagareddy/urdf/with-electronics/johnny_with_electronics/")
    base = None
    for b in r.iter("body"):
        n = b.get("name", ""); i = b.find("inertial")
        if n == "base_link": base = b
        if i is None: continue
        if any(n.startswith(k) for k in ELEC) or n.startswith("Battery_21700"): s = max(a, 1e-3)
        elif n in ("left_foot_1", "right_foot_1"): s = (0.043512 + (1 - a) * (0.2755 - 0.043512)) / 0.043512
        else: continue
        i.set("mass", str(float(i.get("mass")) * s))
        i.set("fullinertia", " ".join(str(float(v) * s) for v in i.get("fullinertia").split()))
    if a < 1:
        for k, (m, p) in enumerate(FRONT):
            fb = ET.SubElement(base, "body", name=f"front_cell_ballast_{k}")
            ET.SubElement(fb, "inertial", mass=str(m * (1 - a)), pos=p, fullinertia=" ".join(str(float(v) * (1 - a) + 1e-12) for v in CELL_I.split()))
    ET.ElementTree(r).write(f"{out}/m_{a:.1f}.xml")
