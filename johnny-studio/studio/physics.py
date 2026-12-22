"""Physics check of a gesture in MuJoCo before it runs on the real robot.

Johnny stands on the floor at the gesture's start pose, holds it for `settle` s, then tracks the same min-jerk
timeline the Pi plays (keyframes shifted by lead_in). The servo model matches the RL setup that transferred best:
position actuators kp 17, 3 N*m force limit (from johnny_e1.xml) plus joint damping 0.64, armature 0.01,
frictionloss 0.05 (STS3215 back-EMF / gearbox, see johnny-rl notes). Self-collision is off (as in the RL envs).

Returns frames for the UI to replay (base pose + joints at 30 fps) and a verdict:
  fell       - torso tilt > 45 deg or base dropped > 35 % of standing height
  max_tilt   - worst torso tilt (deg) during the gesture
  peak_torque- per joint, |actuator force| max (N*m) vs the 3 N*m stall limit
  slip       - how far the feet slid (m)
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

import model_export

_cache = {}


def _model(xml):
    if xml not in _cache:
        m = mujoco.MjModel.from_xml_path(xml)
        m.opt.timestep = 0.002
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                d = m.jnt_dofadr[j]
                m.dof_damping[d], m.dof_armature[d], m.dof_frictionloss[d] = 0.64, 0.01, 0.05
        for g in range(m.ngeom):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE:
                m.geom_contype[g], m.geom_conaffinity[g] = 2, 1  # robot<->floor only
        _cache[xml] = m
    return _cache[xml]


def min_jerk(u):
    u = min(1.0, max(0.0, u))
    return u ** 3 * (10 - 15 * u + 6 * u * u)


def simulate(gesture: dict, start_q: dict, xml: str = model_export.DEFAULT_XML, settle: float = 0.6, fps: int = 30):
    m = _model(xml)
    d = mujoco.MjData(m)
    hinge = {m.joint(j).name: j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}
    act_of = {m.joint(m.actuator_trnid[a, 0]).name: a for a in range(m.nu)}
    names = list(hinge)

    # timeline identical to the Pi player
    kfs = sorted(gesture["keyframes"], key=lambda k: k["t"])
    kf0 = kfs[0] if kfs else {"t": 0, "q": {}}
    delta = max([abs(v - start_q.get(n, 0.0)) for n, v in kf0["q"].items()] or [0.0])
    lead = max(float(gesture.get("lead_in", 1.0)), 1.875 * delta / 1.0 - float(kf0["t"]))  # = agent lead_in_time
    times, poses, last = [0.0], [dict(start_q)], dict(start_q)
    for k in kfs:
        last = {**last, **k["q"]}
        times.append(lead + float(k["t"])); poses.append(dict(last))
    loops = int(gesture.get("loops", 1))
    T = times[-1]
    # min-jerk peak speed = 1.875 * delta / duration; STS3215 no-load speed ~4.7 rad/s at 12 V
    speed = {n: 0.0 for n in names}
    for i in range(len(times) - 1):
        dt = max(1e-6, times[i + 1] - times[i])
        for n in names:
            dq = abs(poses[i + 1].get(n, poses[i].get(n, 0.0)) - poses[i].get(n, 0.0))
            speed[n] = max(speed[n], 1.875 * dq / dt)

    def target(t):
        if t <= 0:
            return poses[0]
        t = t % T if loops > 1 and t < T * loops else min(t, T)
        i = max(0, min(len(times) - 2, int(np.searchsorted(times, t, side="right")) - 1))
        u = min_jerk((t - times[i]) / max(1e-6, times[i + 1] - times[i]))
        return {n: poses[i].get(n, 0.0) * (1 - u) + poses[i + 1].get(n, poses[i].get(n, 0.0)) * u for n in names}

    # stand at the start pose with the lowest point 2 mm above the floor
    mujoco.mj_resetData(m, d)
    for n, j in hinge.items():
        d.qpos[m.jnt_qposadr[j]] = start_q.get(n, 0.0)
    mujoco.mj_kinematics(m, d)
    zmin = min(_geom_zmin(m, d, g) for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH)
    d.qpos[2] += 0.002 - zmin
    mujoco.mj_forward(m, d)
    h0 = float(d.qpos[2])
    foot_ids = [b for b in range(m.nbody) if "ankle-roll" in m.body(b).name or "ankle_roll" in m.body(b).name]
    foot0 = d.xpos[foot_ids].copy() if foot_ids else None

    frames, peak, max_tilt, min_h, fell_at = [], {n: 0.0 for n in names}, 0.0, h0, None
    total = settle + T * loops
    steps = int(total / m.opt.timestep)
    every = max(1, int(round(1 / fps / m.opt.timestep)))
    for k in range(steps + 1):
        t = k * m.opt.timestep - settle
        q = target(t)
        for n, a in act_of.items():
            d.ctrl[a] = q.get(n, 0.0)
        mujoco.mj_step(m, d)
        for n, a in act_of.items():
            peak[n] = max(peak[n], abs(float(d.actuator_force[a])))
        zaxis = d.xmat[1].reshape(3, 3)[:, 2]
        tilt = math.degrees(math.acos(max(-1, min(1, zaxis[2]))))
        max_tilt, min_h = max(max_tilt, tilt), min(min_h, float(d.qpos[2]))
        if fell_at is None and (tilt > 45 or d.qpos[2] < h0 - 0.35 * 0.35):
            fell_at = max(0.0, t)
        if k % every == 0:
            frames.append(dict(t=round(t, 3), root=[round(float(v), 5) for v in d.qpos[:7]],
                               q={n: round(float(d.qpos[m.jnt_qposadr[j]]), 4) for n, j in hinge.items()}))
    slip = float(np.max(np.linalg.norm((d.xpos[foot_ids] - foot0)[:, :2], axis=1))) if foot_ids else 0.0
    lim = float(m.actuator_forcerange[0][1]) if m.actuator_forcelimited[0] else 3.0
    return dict(frames=frames, fps=fps, settle=settle, duration=T * loops, fell=fell_at is not None, fell_at=fell_at,
                max_tilt=round(max_tilt, 1), height_drop=round(h0 - min_h, 4), slip=round(slip, 4), torque_limit=lim,
                peak_torque={n: round(v, 2) for n, v in sorted(peak.items(), key=lambda kv: -kv[1])},
                saturated=[n for n, v in peak.items() if v >= 0.98 * lim],
                peak_speed={n: round(v, 2) for n, v in speed.items() if v > 0},
                too_fast=[n for n, v in speed.items() if v > 4.7])


def _geom_zmin(m, d, g):
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    return float((v @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min() + d.geom_xpos[g][2])


if __name__ == "__main__":
    import json, sys, time
    from pathlib import Path
    g = json.loads(Path(sys.argv[1]).read_text())
    t0 = time.time()
    r = simulate(g, {})
    print(f"{len(r['frames'])} frames in {time.time() - t0:.2f}s  fell={r['fell']} at {r['fell_at']}  max_tilt={r['max_tilt']}° "
          f"drop={r['height_drop']*1000:.1f} mm slip={r['slip']*1000:.1f} mm  saturated={r['saturated']}")
    print("peak torque:", list(r["peak_torque"].items())[:6])
