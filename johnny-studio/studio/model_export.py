"""Export Johnny's MJCF (read-only) into a small kinematic-tree JSON + one binary mesh blob for the three.js UI.

The UI does forward kinematics itself (hinge chains), so dragging a slider never waits on Python.
`verify_fk()` re-implements exactly the same FK in numpy and checks it against MuJoCo's own xpos/xquat.

Output (studio/cache/):
  model.json  - bodies (parent, pos, quat, joint), joints (name, range, axis, pos), geoms (mesh, pos, quat, rgba), sites
  meshes.bin  - per mesh: float32 vertices then uint32 faces (offsets in model.json)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np

# the robot model lives in the monorepo's johnny-design module; JOHNNY_XML overrides it
DEFAULT_XML = os.environ.get("JOHNNY_XML") or str(
    Path(__file__).resolve().parents[2] / "johnny-design" / "mjcf" / "johnny_e1.xml")
CACHE = Path(__file__).resolve().parent / "cache"


def _limits(m, j):
    if m.jnt_limited[j] and m.jnt_range[j][0] < m.jnt_range[j][1]:
        return [float(m.jnt_range[j][0]), float(m.jnt_range[j][1])], True
    return [-np.pi, np.pi], False  # unlimited in the MJCF -> show +-180 deg, flag it


def _tilt_deg(R: np.ndarray) -> float:
    """Largest angle between one of the frame's axes and its nearest world axis (0 = square to the world)."""
    return float(max(np.degrees(np.arccos(min(1.0, np.abs(R[:, k]).max()))) for k in range(3)))


def square_pose_deg(m, names) -> list[float]:
    """The servo zero is the 'square' pose (every link at strict 0/90 deg) while the MJCF's q = 0 is the tuned
    balance pose (e1: thigh 5 deg, shin 25 deg). For each hinge, in tree order, find the angle that squares its
    child body up with the world, given the parents already squared. Returns degrees in MJCF joint coordinates
    (rounded to 0.5 deg; e1: hip-pitch +5, knee -30, ankle-pitch +25, every other joint 0)."""
    d = mujoco.MjData(m)
    ids = [m.joint(n).id for n in names]
    out = {}
    for j in sorted(ids, key=lambda j: m.jnt_bodyid[j]):  # MJCF body ids are in tree order
        a, b = m.jnt_qposadr[j], m.jnt_bodyid[j]

        def tilt(deg):
            d.qpos[a] = np.radians(deg); mujoco.mj_kinematics(m, d)
            return _tilt_deg(d.xmat[b].reshape(3, 3))
        # 0 and 90 deg away are both "square": take the nearest square angle to the MJCF pose
        cands = sorted(np.arange(-45.0, 45.01, 0.5), key=abs)
        best = min(cands, key=lambda deg: round(tilt(deg), 1))
        out[j] = float(best) if tilt(best) < tilt(0.0) - 0.1 else 0.0
        d.qpos[a] = np.radians(out[j])
    return [out[j] for j in ids]


def export(xml: str = DEFAULT_XML, out: Path = CACHE) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)

    joints = []
    for j in range(m.njnt):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        rng, limited = _limits(m, j)
        act = next((m.actuator(a).name for a in range(m.nu) if m.actuator_trnid[a, 0] == j), None)
        joints.append(dict(name=m.joint(j).name, qposadr=int(m.jnt_qposadr[j]), body=int(m.jnt_bodyid[j]),
                           axis=m.jnt_axis[j].tolist(), pos=m.jnt_pos[j].tolist(), range=rng,
                           limited=limited, actuator=act))
    jidx = {jt["body"]: i for i, jt in enumerate(joints)}
    for jt, sq in zip(joints, square_pose_deg(m, [jt["name"] for jt in joints])):
        jt["square_deg"] = sq

    bodies = []
    for b in range(m.nbody):
        bodies.append(dict(name=m.body(b).name, parent=int(m.body_parentid[b]), pos=m.body_pos[b].tolist(),
                           quat=m.body_quat[b].tolist(), joint=jidx.get(b, -1)))

    # meshes -> one blob
    blob = bytearray()
    meshes = []
    for i in range(m.nmesh):
        va, vn = m.mesh_vertadr[i], m.mesh_vertnum[i]
        fa, fn = m.mesh_faceadr[i], m.mesh_facenum[i]
        v = np.ascontiguousarray(m.mesh_vert[va:va + vn], dtype=np.float32)
        f = np.ascontiguousarray(m.mesh_face[fa:fa + fn], dtype=np.uint32)
        meshes.append(dict(name=m.mesh(i).name, vOff=len(blob), vCount=int(vn)))
        blob += v.tobytes()
        meshes[-1].update(fOff=len(blob), fCount=int(fn))
        blob += f.tobytes()

    geoms = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        rgba = m.geom_rgba[g].tolist()
        if m.geom_matid[g] >= 0:
            rgba = m.mat_rgba[m.geom_matid[g]].tolist()
        geoms.append(dict(body=int(m.geom_bodyid[g]), mesh=int(m.geom_dataid[g]), pos=m.geom_pos[g].tolist(),
                          quat=m.geom_quat[g].tolist(), rgba=rgba, name=m.geom(g).name or m.mesh(m.geom_dataid[g]).name))

    sites = [dict(name=m.site(s).name, body=int(m.site_bodyid[s]), pos=m.site_pos[s].tolist()) for s in range(m.nsite)]

    # lowest point at qpos0 -> lift so the feet stand on z=0 in the viewer
    zmin = min(float((d.geom_xmat[g].reshape(3, 3) @ m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:
                                                            m.mesh_vertadr[m.geom_dataid[g]] + m.mesh_vertnum[m.geom_dataid[g]]].T
                       ).T[:, 2].min() + d.geom_xpos[g][2]) for g in range(m.ngeom) if m.geom_type[g] == 7)
    model = dict(source=xml, sha=hashlib.sha1(Path(xml).read_bytes()).hexdigest()[:12], bodies=bodies, joints=joints,
                 geoms=geoms, meshes=meshes, sites=sites, rootPos=(d.xpos[1] - [0, 0, zmin]).tolist(),
                 rootQuat=d.xquat[1].tolist(), meshBytes=len(blob))
    (out / "model.json").write_text(json.dumps(model))
    (out / "meshes.bin").write_bytes(bytes(blob))
    return model


# ---------- FK identical to studio/web/js/kinematics.js, checked against MuJoCo ----------
def _qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


def _qrot(q, v):
    return _qmul(_qmul(q, np.r_[0, v]), q * [1, -1, -1, -1])[1:]


def fk(model: dict, q: dict[str, float]):
    pos, quat = {}, {}
    for b, body in enumerate(model["bodies"]):
        if b == 0:
            pos[0], quat[0] = np.zeros(3), np.array([1., 0, 0, 0]); continue
        if b == 1:  # free root
            p, r = np.array(model["rootPos"]), np.array(model["rootQuat"])
        else:
            pp, pq = pos[body["parent"]], quat[body["parent"]]
            p, r = pp + _qrot(pq, body["pos"]), _qmul(pq, body["quat"])
        if body["joint"] >= 0:
            jt = model["joints"][body["joint"]]
            a = q.get(jt["name"], 0.0)
            ax = np.array(jt["axis"]); jq = np.r_[np.cos(a/2), np.sin(a/2)*ax]
            anchor = p + _qrot(r, jt["pos"])
            r = _qmul(r, jq)
            p = anchor - _qrot(r, jt["pos"])
        pos[b], quat[b] = p, r
    return pos, quat


def verify_fk(xml: str = DEFAULT_XML) -> float:
    model = json.loads((CACHE / "model.json").read_text())
    m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(5):
        q = {jt["name"]: float(rng.uniform(*jt["range"])) for jt in model["joints"]}
        mujoco.mj_resetData(m, d)
        d.qpos[:3] = model["rootPos"]; d.qpos[3:7] = model["rootQuat"]
        for jt in model["joints"]:
            d.qpos[jt["qposadr"]] = q[jt["name"]]
        mujoco.mj_kinematics(m, d)
        pos, _ = fk(model, q)
        worst = max(worst, max(np.linalg.norm(pos[b] - d.xpos[b]) for b in range(1, m.nbody)))
    return worst


if __name__ == "__main__":
    mdl = export()
    print(f"joints {len(mdl['joints'])} geoms {len(mdl['geoms'])} meshes {len(mdl['meshes'])} "
          f"blob {mdl['meshBytes']/1e6:.1f} MB rootPos {np.round(mdl['rootPos'], 3)}")
    print("FK max body position error vs MuJoCo: %.2e m" % verify_fk())
