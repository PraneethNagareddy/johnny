"""Fit the sim servo model to a real STS3215 system-ID log from johnny-core's `johnny-sysid` tool.

The robot is simulated with the base FIXED in the air (the root free joint is removed) and every other joint held by its
position servo at the test pose. Only the tested joint follows the logged goal sequence. Fitted, for that joint:
  kp (N m/rad), damping (N m s/rad), armature (kg m^2), frictionloss (N m), stall torque (N m), no-load speed (rad/s),
  latency (s, goal -> motion, incl. bus + read delay)
Loss: mean squared position error (rad^2) over the log; optimiser: CEM on log-parameters (no scipy needed).

  ../.mjvenv/bin/python fit_sysid.py --csv out_right-arm-elbow.csv out_right-arm-pitch.csv --out fit.json   # johnny-sysid/2
  ../.mjvenv/bin/python fit_sysid.py --csv log.csv --joint right-arm-elbow [--pose pose.json]               # v1 log
  ../.mjvenv/bin/python fit_sysid.py --selftest        # synthetic log with known parameters -> check recovery

CSV columns used: t_s, goal_rad, pos_rad (johnny-sysid/1). pose.json: {"joint-name": rad, ...} for the other joints
(MJCF coords); default = rest pose with the arms hanging down.
"""
import argparse, csv, json, os
import numpy as np
import mujoco

XML = "/Users/nagareddy/urdf/with-electronics/johnny_with_electronics/johnny_e1.xml"
SIM = dict(kp=17.0, damping=0.64, armature=0.01, frictionloss=0.05, stall=3.0, speed=4.7, latency=0.0)
KEYS = ["kp", "damping", "armature", "frictionloss", "stall", "speed", "latency"]
LO = dict(kp=3, damping=0.02, armature=0.0005, frictionloss=0.002, stall=0.5, speed=1.0, latency=0.0)
HI = dict(kp=80, damping=5.0, armature=0.08, frictionloss=0.5, stall=6.0, speed=12.0, latency=0.08)


class JointSim:
    def __init__(self, joint, pose=None, xml=XML):
        spec = mujoco.MjSpec.from_file(xml)
        spec.meshdir = xml.rsplit("/", 1)[0] + "/" + (spec.meshdir or "")
        for j in list(spec.joints):
            if j.type == mujoco.mjtJoint.mjJNT_FREE:
                spec.delete(j)
        self.m = spec.compile(); self.d = mujoco.MjData(self.m)
        m = self.m
        self.act = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a, 0])): a for a in range(m.nu)}
        self.a = self.act[joint]; self.jid = int(m.actuator_trnid[self.a, 0])
        self.qa, self.da = m.jnt_qposadr[self.jid], m.jnt_dofadr[self.jid]
        self.hold = m.qpos0.copy()
        if pose is None:   # arms hanging down (as the policies stand)
            pose = {"left-arm-pitch": 1.4, "right-arm-pitch": -1.4}
        for n, v in pose.items():
            jj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n); self.hold[m.jnt_qposadr[jj]] = v
        # other joints: sim defaults (they only need to hold still)
        for n, a in self.act.items():
            jj = int(m.actuator_trnid[a, 0]); m.dof_damping[m.jnt_dofadr[jj]] = 0.64; m.dof_armature[m.jnt_dofadr[jj]] = 0.01
        self.fr0 = m.actuator_forcerange.copy()

    def run(self, t, goal, p, q_init=None):
        m, d = self.m, self.d; a = self.a
        m.actuator_gainprm[a, 0] = p["kp"]; m.actuator_biasprm[a, 1] = -p["kp"]
        m.dof_damping[self.da] = p["damping"]; m.dof_armature[self.da] = p["armature"]; m.dof_frictionloss[self.da] = p["frictionloss"]
        mujoco.mj_resetData(m, d); d.qpos[:] = self.hold
        if q_init is not None:
            d.qpos[self.qa] = q_init
        ctrl = np.array([self.hold[m.jnt_qposadr[int(m.actuator_trnid[k, 0])]] for k in range(m.nu)])
        mujoco.mj_forward(m, d)
        dt = m.opt.timestep; n = int(np.ceil(t[-1] / dt)) + 1
        ts = np.arange(n) * dt
        g = np.interp(ts - p["latency"], t, goal, left=goal[0])            # delayed goal (linear between log samples)
        out = np.empty(n)
        for k in range(n):
            ctrl[a] = g[k]; d.ctrl[:] = ctrl
            qd = d.qvel[self.da]                                          # torque-speed curve on the tested servo
            m.actuator_forcerange[a] = [-p["stall"] * np.clip(1 + qd / p["speed"], 0, 1), p["stall"] * np.clip(1 - qd / p["speed"], 0, 1)]
            mujoco.mj_step(m, d)
            out[k] = d.qpos[self.qa]
            if not np.isfinite(out[k]):
                return None
        return np.interp(t, ts, out)


def loss(sim, t, goal, pos, p):
    """Single log, or (sim=None) a list of logs in `t` = [(sim, t, goal, pos), ...] sharing the servo parameters."""
    if sim is None:
        return float(np.mean([loss(*L, p) for L in t]))
    y = sim.run(t, goal, p, q_init=pos[0])
    return 1e3 if y is None else float(np.mean((y - pos) ** 2))


def fit(sim, t, goal, pos, iters=25, pop=24, elite=6, seed=0, fixed=None):
    rng = np.random.default_rng(seed)
    fixed = fixed or {}
    free = [k for k in KEYS if k not in fixed]
    lo = np.array([np.log(LO[k] + 1e-4) for k in free]); hi = np.array([np.log(HI[k] + 1e-4) for k in free])
    mu = np.array([np.log(SIM[k] + 1e-4) for k in free]); sd = (hi - lo) / 4
    best = (np.inf, None)
    for it in range(iters):
        X = np.clip(mu + sd * rng.standard_normal((pop, len(free))), lo, hi)
        L = []
        for x in X:
            p = dict(fixed, **{k: float(np.exp(v) - 1e-4) for k, v in zip(free, x)}); L.append(loss(sim, t, goal, pos, p))
            if L[-1] < best[0]:
                best = (L[-1], p)
        E = X[np.argsort(L)[:elite]]
        mu, sd = E.mean(0), np.maximum(E.std(0), (hi - lo) * 0.01)
    return best


def step_latency(t, goal, pos, ticks=3):
    """Pure delay from the step edges: time from a goal jump to the first motion of > `ticks` encoder ticks, minus the
    same quantity simulated with zero latency (the servo's own dynamic onset)."""
    edges = np.where(np.abs(np.diff(goal)) > 0.05)[0] + 1
    res = []
    for e in edges:
        p0 = pos[e - 1]; thr = ticks * 2 * np.pi / 4096
        k = np.argmax(np.abs(pos[e:] - p0) > thr)
        if k > 0:
            res.append(t[e + k] - t[e])
    return float(np.median(res)) if res else 0.0


def fit_multi(logs, iters=40):
    """Shared servo parameters over several logs (different joints / loads): latency = mean step-onset estimate."""
    lats = []
    for sim, t, goal, pos in logs:
        y0 = sim.run(t, goal, SIM, q_init=pos[0]); q = 2 * np.pi / 4096
        lats.append(step_latency(t, goal, pos) - step_latency(t, goal, np.round(y0 / q) * q))
    lat = float(np.clip(np.mean(lats), 0, HI["latency"]))
    return fit(None, logs, None, None, iters=iters, fixed={"latency": lat}), lat


def fit_staged(sim, t, goal, pos, iters=40):
    """1) latency from step onsets (vs the zero-latency simulated onset), 2) CEM on the rest with latency fixed,
    3) final CEM on everything around the result."""
    l_meas = step_latency(t, goal, pos)
    y0 = sim.run(t, goal, SIM, q_init=pos[0]); l_dyn = step_latency(t, goal, np.round(y0 / (2 * np.pi / 4096)) * (2 * np.pi / 4096))
    lat = float(np.clip(l_meas - l_dyn, 0, HI["latency"]))
    b1 = fit(sim, t, goal, pos, iters=iters, fixed={"latency": lat})
    return b1, lat


def read_csv(path):
    r = list(csv.DictReader(open(path)))
    return (np.array([float(x["t_s"]) for x in r]), np.array([float(x["goal_rad"]) for x in r]),
            np.array([float(x["pos_rad"]) for x in r]), [x.get("phase", "") for x in r])


def make_plan(amp_steps=(0.1, -0.1, 0.3, -0.3, 0.6, -0.6), chirp=0.1):
    t = np.arange(0, 22, 0.005); goal = np.zeros_like(t)
    for i, v in enumerate(amp_steps):
        goal[(t >= 1 + 1.5 * i) & (t < 2 + 1.5 * i)] = v
    m = t >= 11; tc = t[m] - 11; f = 0.2 + (8 - 0.2) * tc / 11
    goal[m] = chirp * np.sin(2 * np.pi * np.cumsum(f) * 0.005)
    return t, goal


def selftest_multi():
    true = dict(kp=24.0, damping=0.35, armature=0.006, frictionloss=0.08, stall=2.6, speed=5.5, latency=0.012)
    logs = []
    for j in ("right-arm-elbow", "right-arm-pitch"):
        t, goal = make_plan(); sim = JointSim(j); goal = goal + sim.hold[sim.qa]
        pos = sim.run(t, goal, true, q_init=goal[0]); q = 2 * np.pi / 4096; pos = np.round(pos / q) * q
        logs.append((sim, t, goal, pos))
    best, lat = fit_multi(logs, iters=30)
    print(f"selftest_multi (elbow + arm-pitch, steps up to 0.6 rad): latency est {lat*1000:.1f} ms; loss defaults "
          f"{loss(None, logs, None, None, SIM):.2e}, true {loss(None, logs, None, None, true):.2e}, fitted {best[0]:.2e}")
    for k in KEYS:
        print(f"  {k:12s} true {true[k]:8.4f}  fitted {best[1][k]:8.4f}")


def selftest(joint="right-arm-elbow"):
    """Synthetic log: johnny-sysid plan (settle, steps +-0.1/+-0.3, chirp 0.2-8 Hz 0.1 rad) at 200 Hz, simulated with
    KNOWN parameters, quantised to 4096 ticks; the fit must recover the response."""
    t = np.arange(0, 20, 0.005)
    goal = np.zeros_like(t)
    for i, v in enumerate([0.1, -0.1, 0.3, -0.3]):
        goal[(t >= 2 + 2 * i) & (t < 3 + 2 * i)] = v
    m = t >= 10; tc = t[m] - 10; f = 0.2 + (8 - 0.2) * tc / 10
    goal[m] = 0.1 * np.sin(2 * np.pi * np.cumsum(f) * 0.005)
    true = dict(kp=24.0, damping=0.35, armature=0.006, frictionloss=0.08, stall=2.6, speed=5.5, latency=0.012)
    sim = JointSim(joint)
    goal = goal + sim.hold[sim.qa]
    pos = sim.run(t, goal, true, q_init=goal[0])
    pos = np.round(pos / (2 * np.pi / 4096)) * (2 * np.pi / 4096)
    l_sim = loss(sim, t, goal, pos, SIM)
    l_true = loss(sim, t, goal, pos, true)
    best, lat = fit_staged(sim, t, goal, pos, iters=30)
    print(f"selftest {joint}: step-onset latency estimate {lat*1000:.1f} ms (true {true['latency']*1000:.0f}); "
          f"loss sim-defaults {l_sim:.2e}, true params {l_true:.2e}, fitted {best[0]:.2e}")
    for k in KEYS:
        print(f"  {k:12s} true {true[k]:8.4f}  fitted {best[1][k]:8.4f}  sim default {SIM[k]:8.4f}")


def load_v2(path):
    """johnny-sysid/2 CSV (+ <csv>.json). Returns dict with joint, pose, t, goal, pos (absolute MJCF rad), static phase
    samples and the bus timing. Bus delay is removed using the timestamps: goals are placed at t_ack_us (the servo has
    the command) and positions at t_read_us (when the read reply arrived), then positions are resampled onto the goal
    timeline, so the fitted `latency` is only what happens inside the servo."""
    meta = json.load(open(path + ".json"))
    assert meta.get("format", "").startswith("johnny-sysid/"), meta.get("format")
    r = list(csv.DictReader(open(path)))
    pose = {k: v for k, v in (meta.get("start_pose_mjcf_rad") or {}).items() if v is not None}
    joint, sign = meta["joint"], float(meta.get("sign", 1))
    q0 = pose.get(joint, 0.0)
    col = lambda k: np.array([float(x[k]) for x in r])
    if "t_ack_us" in r[0]:
        tg, tp = col("t_ack_us") * 1e-6, col("t_read_us") * 1e-6
    else:
        tg = tp = col("t_s")
    goal = q0 + sign * col("goal_rad"); pos = q0 + sign * col("pos_rad")
    pos_on_tg = np.interp(tg, tp, pos)
    ph = [x["phase"] for x in r]
    st = np.array([p_ == "static" for p_ in ph])
    bus = {"ack_ms_median": float(np.median(tg - col("t_write_us") * 1e-6) * 1e3) if "t_write_us" in r[0] else None,
           "read_after_ack_ms_median": float(np.median(tp - tg) * 1e3)}
    return dict(joint=joint, pose=pose, t=tg - tg[0], goal=goal, pos=pos_on_tg, static=st,
                load_pct=col("load_pct") * sign if "load_pct" in r[0] else None, bus=bus, meta=meta)


def static_load_calibration(sim, L):
    """Gravity torque (sim, N m) on the joint in the static pose vs the mean measured load_pct -> N m per load %.
    Also reports the sim-predicted load % with the 3 N m stall model. Pose the limb horizontal for a useful number."""
    if L["load_pct"] is None or not L["static"].any():
        return None
    m, d = sim.m, sim.d
    mujoco.mj_resetData(m, d); d.qpos[:] = sim.hold; d.qpos[sim.qa] = float(np.mean(L["pos"][L["static"]]))
    mujoco.mj_forward(m, d)
    tau_g = float(d.qfrc_bias[sim.da])                    # torque the servo must hold (static: bias = gravity)
    lp = float(np.mean(L["load_pct"][L["static"]]))
    return {"gravity_torque_Nm": tau_g, "load_pct_mean": lp, "Nm_per_pct": (tau_g / lp) if abs(lp) > 0.5 else None,
            "sim_pred_load_pct": 100 * tau_g / SIM["stall"],
            "note": "if Nm_per_pct * 100 differs from 3 N m, the load register is not % of a 3 N m stall"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", help="johnny-sysid/2 CSVs (each with <csv>.json); parameters are SHARED across them")
    ap.add_argument("--joint", help="v1 CSV only"); ap.add_argument("--pose", help="v1 CSV only"); ap.add_argument("--out")
    ap.add_argument("--iters", type=int, default=30); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest_multi()
    logs, info = [], []
    for path in a.csv:
        if os.path.exists(path + ".json"):
            L = load_v2(path); sim = JointSim(L["joint"], L["pose"] or None)
        else:                                       # v1: no metadata
            t, goal, pos, _ = read_csv(path); sim = JointSim(a.joint, json.load(open(a.pose)) if a.pose else None)
            q0 = sim.hold[sim.qa]; L = dict(joint=a.joint, t=t, goal=goal + q0, pos=pos + q0, static=np.zeros(len(t), bool), load_pct=None, bus=None)
        logs.append((sim, L["t"], L["goal"], L["pos"]))
        info.append({"csv": path, "joint": L["joint"], "bus_timing": L["bus"], "static_load": static_load_calibration(sim, L),
                     "rmse_sim_defaults_rad": float(np.sqrt(loss(sim, L["t"], L["goal"], L["pos"], SIM)))})
    best, lat = fit_multi(logs, iters=a.iters)
    for k, lg in enumerate(logs):
        info[k]["rmse_fitted_rad"] = float(np.sqrt(loss(*lg, best[1])))
    res = {"format": "johnny-sysid-fit/1", "logs": info, "fitted": best[1], "latency_step_onset_s": lat, "sim_defaults": SIM,
           "train_flags": f"--kp {best[1]['kp']:.2f} --joint-damping {best[1]['damping']:.3f} --armature {best[1]['armature']:.4f} "
                          f"--frictionloss {best[1]['frictionloss']:.3f} (stall {best[1]['stall']:.2f} N m, speed {best[1]['speed']:.2f} rad/s)"}
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
