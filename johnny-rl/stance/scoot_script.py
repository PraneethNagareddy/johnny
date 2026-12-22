"""Seated SCOOT for Johnny (for magnetic auto-docking): sit on the floor (sitc script), then shuffle the bottom
BACKWARD (dock) or FORWARD (undock) with a repeating leg/arm cycle, then return to the seated pose.

A script = K cycle keyframes (6 symmetric params, as sit_script/getup_script: hip pitch, knee, ankle pitch, arm pitch,
arm roll, elbow) + K segment durations (fK -> f0 closes the loop). Played: seated -> f0 -> f1 .. fK-1 -> f0 (x ncyc)
-> seated pose (last sitc frame), held 1.5 s. Min-jerk between keyframes.

Friction is 0.8 on every geom (feet, battery holder, hands), so the cycle has to SHIFT WEIGHT: load the feet (lean,
hands behind to unload the bottom) during the stroke and unload them on the return.

Score (higher is better), mean over start seeds (random heading, slightly different sit):
    3 * 100 * progress speed (m/s, pelvis displacement along the wanted direction / scoot time)     ~ cm/s
  -  10 * |sideways drift| (m)  -  1 * |heading change| (rad)   (weights: SCOOT_W=prog,lat,yaw)          docking needs a straight line
  -  10 * max(0, 0.5 - min up_z)        never lie back / topple (up_z = torso vertical component)
  -   5 * [not seated at the end: seat contact + up_z > 0.6]
  -   0.3 * mean |torso angular velocity| (rad/s)                        smooth, no thrashing

    python ../stance/scoot_script.py --dir back --iters 40          # -> stance/keyframes/scoot_back.json
    python ../stance/scoot_script.py --dir fwd  --iters 40          # -> stance/keyframes/scoot_fwd.json
    python ../stance/scoot_script.py --dir back --play ../stance/keyframes/scoot_back.json --video scoot.mp4
Model: JOHNNY_XML env var (as getup_script.py).
"""
import sys, json, argparse, numpy as np, mujoco
from multiprocessing import Pool
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "rl"), str(_ROOT / "stance")]
KEYFRAMES = _ROOT / "stance" / "keyframes"
import getup_script as g
import sit_script as S

import os
W_PROG, W_LAT, W_YAW = (float(x) for x in os.environ.get("SCOOT_W", "3,30,15").split(","))   # progress / drift weights
W_ANG = float(os.environ.get("SCOOT_ANG", "1.0")); DMIN = float(os.environ.get("SCOOT_DMIN", "0.4"))   # smoothness
SIT_JSON = KEYFRAMES / "sit_script_sitc_e1.json"
LO = np.array([-2.09, 0.0, -1.2, 0.0, -2.0, -2.0]); HI = np.array([0.6, 1.55, 1.5, 3.0, 2.0, 2.0])
GUESS = {
    # backward: tuck feet near the bottom, hands behind; press hands + push the legs out (bottom slides back);
    # unload the feet and pull them back in
    "back": dict(frames=[[-1.9, 1.4, 0.5, 1.6, 0.9, 0.0],     # tuck, feet planted close, hands back on the floor
                         [-1.7, 0.8, 0.3, 1.7, 1.2, 0.0],     # press: lean onto the hands, legs start pushing
                         [-1.6, 0.2, 0.2, 1.6, 0.9, 0.0],     # legs out
                         [-2.0, 0.9, 0.2, 1.5, 0.6, 0.0]],    # lift/retract feet
                 durs=[0.6, 0.6, 0.6, 0.6]),
    # forward: reach the feet out, dig the heels in, lean forward and pull the bottom toward the feet
    "fwd": dict(frames=[[-1.6, 0.2, 0.2, 1.5, 0.0, 0.0],      # legs out, heels down
                        [-1.9, 0.8, 0.4, 1.4, -0.6, 0.0],     # lean forward, arms forward, pull
                        [-2.0, 1.4, 0.5, 1.4, -0.8, 0.0],     # tucked, bottom drawn to the feet
                        [-1.8, 0.9, 0.2, 1.6, 0.5, 0.0]],     # unload heels (lean back on the hands), reach out
                durs=[0.6, 0.6, 0.6, 0.6]),
    # bottom walk (half cycle; the other half is the mirror): lean onto the right buttock, left foot planted close
    # pushes while the left hip slides back; then the left leg extends and the weight shifts
    "back_alt": dict(frames=[[-1.9, 1.3, 0.5, 0.0, -1.7, 0.3, 0.2, 0.2, 1.6, 0.8, 0.4, 0.0],
                             [-1.7, 0.7, 0.3, 0.0, -1.7, 0.4, 0.2, 0.1, 1.6, 1.0, 0.6, 0.0],
                             [-1.6, 0.3, 0.2, 0.1, -1.8, 0.8, 0.3, 0.0, 1.6, 0.6, 0.8, 0.0]],
                     durs=[0.5, 0.5, 0.5]),
    "fwd_alt": dict(frames=[[-1.6, 0.3, 0.2, 0.0, -1.8, 0.8, 0.3, 0.2, 1.5, 0.0, 0.0, 0.0],
                            [-1.9, 1.0, 0.4, 0.0, -1.7, 0.5, 0.2, 0.1, 1.5, -0.4, 0.2, 0.0],
                            [-2.0, 1.3, 0.5, 0.1, -1.6, 0.3, 0.2, 0.0, 1.5, -0.2, -0.2, 0.0]],
                    durs=[0.5, 0.5, 0.5]),
}


class ScootPlayer(S.SitPlayer):
    def __init__(self, sit_path=SIT_JSON):
        super().__init__()
        self.sit = json.load(open(sit_path)); self.snap = {}; self.asym = (0.0, 0.0)
        J = self.env.joint_names.index
        self._asym_idx = [(J("left-hip-pitch"), J("right-hip-pitch")), (J("left-knee"), J("right-knee"))]

    def target(self, frame):
        """Symmetric keyframe (6 params) or ALTERNATING-gait keyframe (12 params: hipL kneeL ankL abdL, hipR kneeR
        ankR abdR, arm pitch, arm roll L, arm roll R, elbow; abd = leg out to the side, sole kept flat), plus steering
        asymmetry (left +a, right -a) on hip pitch and knee. The model is not perfectly left/right symmetric, so a
        symmetric stroke turns; asym cancels it (and steers for docking)."""
        if len(frame) == 12:
            q = super().target([0, 0, 0, frame[8], 0, frame[11]])
            J = self.env.joint_names.index
            for sd, o in (("left", 0), ("right", 4)):
                q[J(f"{sd}-hip-pitch")] += frame[o]; q[J(f"{sd}-knee")] += frame[o + 1]
                q[J(f"{sd}-ankle-pitch")] += frame[o + 2]
                sg = -1 if sd == "left" else 1                       # +hip-yaw = foot to the robot's right
                q[J(f"{sd}-hip-yaw")] += sg * frame[o + 3]; q[J(f"{sd}-ankle-roll")] -= sg * frame[o + 3]
            q[J("left-arm-roll")] += frame[9]; q[J("right-arm-roll")] += frame[10]
        else:
            q = super().target(frame)
        for (l, r), a in zip(self._asym_idx, self.asym):
            q[l] += a; q[r] -= a
        return q

    def seated(self, seed, on_frame=None):
        """Sit down (sitc) from a random-heading stand, hold 1 s; cache the state per seed."""
        e = self.env; m, d = e.model, e.data
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        if seed in self.snap and (on_frame is None or seed < 0):        # seed < 0 = continue from a stored state
            mujoco.mj_setState(m, d, self.snap[seed], spec); mujoco.mj_forward(m, d); return True
        self.reset_standing(seed)
        ok = self.play(self.sit["frames"], self.sit["durs"], 1.0, on_frame=on_frame)
        st = np.empty(mujoco.mj_stateSize(m, spec)); mujoco.mj_getState(m, d, st, spec); self.snap[seed] = st
        return ok

    def heading(self):
        R = self.env.data.xmat[self.env.base]
        f = -np.array([R[1], R[4]]); return f / (np.linalg.norm(f) + 1e-9)     # forward = -y body axis

    def is_seated(self):
        fb = self.floor_bodies(); return bool(fb & self.seat_bodies) and self.env.data.xmat[self.env.base][8] > 0.6

    def scoot(self, frames, durs, seed, direction, ncyc=4, on_frame=None, detail=False, asym=(0.0, 0.0)):
        e = self.env; d = e.data
        self.asym = (0.0, 0.0)
        if not self.seated(seed, on_frame):
            return -20.0
        self.asym = tuple(asym)
        fwd = self.heading(); side = np.array([-fwd[1], fwd[0]]); p0 = d.xpos[e.base][:2].copy()
        yaw0 = np.arctan2(fwd[1], fwd[0])
        if len(frames[0]) == 12:                                   # alternating gait: 2nd half = mirror image
            frames = list(frames) + [mirror(f) for f in frames]; durs = list(durs) * 2
        seq = list(frames) * ncyc + [frames[0], self.sit["frames"][-1]]
        du = [0.5] + list(durs) * ncyc + [0.7]
        du = du[:len(seq)]
        minup, angv = [1.0], []

        def per_step(tt, T):
            minup[0] = min(minup[0], float(d.xmat[e.base][8])); angv.append(float(np.linalg.norm(d.qvel[3:6])))
        ok = self.play(seq[:-1], du[:-1], 0.0, per_step, on_frame)
        self.asym = (0.0, 0.0)                                     # back to the plain seated pose (stand-up start)
        if not ok or not self.play(seq[-1:], du[-1:], 1.5, per_step, on_frame):
            return -20.0
        dp = d.xpos[e.base][:2] - p0; f1 = self.heading()
        prog = float(dp @ fwd) * (1 if direction == "fwd" else -1); lat = float(dp @ side)
        dyaw = float(np.angle(np.exp(1j * (np.arctan2(f1[1], f1[0]) - yaw0))))
        T = sum(du[1:-1]); seated = self.is_seated()
        sc = (W_PROG * 100 * prog / T - W_LAT * abs(lat) - W_YAW * abs(dyaw) - 10 * max(0.0, 0.5 - minup[0])
              - 5 * (not seated) - W_ANG * float(np.mean(angv)))
        if detail:
            return dict(score=sc, prog_cm=100 * prog, speed_cms=100 * prog / T, lat_cm=100 * lat,
                        yaw_deg=np.degrees(dyaw), min_up=minup[0], seated=seated, T=T)
        return sc


def mirror(f):
    return list(f[4:8]) + list(f[0:4]) + [f[8], f[10], f[9], f[11]]


LO12 = np.array([-2.09, 0.0, -1.2, -0.3] * 2 + [0.0, -2.0, -2.0, -2.0]); HI12 = np.array([0.6, 1.55, 1.5, 0.5] * 2 + [3.0, 2.0, 2.0, 2.0])


def pack(fr, du, asym=(0.0, 0.0)): return np.concatenate([np.ravel(fr), du, asym])


def unpack(v, nf, npar=6):
    k = nf * npar
    fr = np.clip(v[:k].reshape(nf, -1), *((LO, HI) if npar == 6 else (LO12, HI12))).tolist()
    return fr, np.clip(v[k:k + nf], DMIN, 1.5).tolist(), np.clip(v[k + nf:k + nf + 2], -0.4, 0.4).tolist()


_SP = None


def _init():
    global _SP
    _SP = ScootPlayer()


def _score(args):
    v, seeds, direction, nf, npar = args
    fr, du, asym = unpack(v, nf, npar)
    return float(np.mean([_SP.scoot(fr, du, s, direction, asym=asym) for s in seeds]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", choices=("back", "fwd"), default="back")
    p.add_argument("--iters", type=int, default=40); p.add_argument("--pop", type=int, default=56)
    p.add_argument("--elite", type=int, default=8); p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--workers", type=int, default=14); p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument("--sig-floor", type=float, default=0.06); p.add_argument("--init", default=None)
    p.add_argument("--tag", default=""); p.add_argument("--play", default=None); p.add_argument("--video", default=None)
    p.add_argument("--alt", action="store_true", help="alternating (bottom-walk) gait, 12 params/frame, mirrored")
    p.add_argument("--asym", default=None, help="override steering 'dhip,dknee' when playing")
    p.add_argument("--ncyc", type=int, default=4); p.add_argument("--n-eval", type=int, default=10)
    a = p.parse_args()

    if a.play:
        P = ScootPlayer(); s = json.load(open(a.play)); out = []; r = None
        if a.video:
            r = mujoco.Renderer(P.env.model, 480, 640); cam = mujoco.MjvCamera(); mujoco.mjv_defaultFreeCamera(P.env.model, cam)
            cam.distance, cam.azimuth, cam.elevation = 0.9, 90, -15

        def grab():
            cam.lookat[:] = P.env.data.subtree_com[P.env.base]; r.update_scene(P.env.data, camera=cam); out.append(r.render().copy())
        for k in range(a.n_eval):
            res = P.scoot(s["frames"], s["durs"], 100 + k, a.dir, a.ncyc, on_frame=grab if (r and k < 1) else None, detail=True,
                          asym=s.get("asym", (0.0, 0.0)) if a.asym is None else [float(x) for x in a.asym.split(",")])
            print(f"seed {k}: " + ("FAIL" if not isinstance(res, dict) else
                  "  ".join(f"{kk} {vv:.2f}" if isinstance(vv, float) else f"{kk} {vv}" for kk, vv in res.items())), flush=True)
        if r:
            import imageio; imageio.mimsave(a.video, out, fps=25); print("wrote", a.video)
        return

    gs = json.load(open(a.init)) if a.init else GUESS[a.dir + ("_alt" if a.alt else "")]
    nf = len(gs["frames"]); npar = len(gs["frames"][0])
    mu = pack(gs["frames"], gs["durs"], gs.get("asym", (0.0, 0.0)))
    sig = np.concatenate([np.full(nf * npar, a.sigma), np.full(nf, 0.15), np.full(2, 0.1)])
    rng = np.random.default_rng(len(a.tag) + (3 if a.dir == "fwd" else 5)); seeds = list(range(a.seeds)); best = (-99, None)
    outp = KEYFRAMES / f"scoot_{a.dir}{a.tag}.json"
    with Pool(a.workers, initializer=_init) as pool:
        for it in range(a.iters):
            pop = [mu] + [mu + sig * rng.standard_normal(len(mu)) for _ in range(a.pop - 1)]
            sc = np.array(pool.map(_score, [(v, seeds, a.dir, nf, npar) for v in pop]))
            o = np.argsort(-sc); el = np.array([pop[i] for i in o[:a.elite]])
            mu, sig = el.mean(0), np.maximum(0.7 * sig + 0.3 * el.std(0), a.sig_floor)
            if sc[o[0]] > best[0]:
                best = (float(sc[o[0]]), pop[o[0]]); fr, du, asym = unpack(best[1], nf, npar)
                json.dump(dict(dir=a.dir, score=best[0], frames=fr, durs=du, asym=asym, sit=str(SIT_JSON)), open(outp, "w"), indent=1)
            print(f"iter {it:2d}: best {sc[o[0]]:.2f} (ever {best[0]:.2f})  elite mean {sc[o[:a.elite]].mean():.2f}  mean-vector {sc[0]:.2f}", flush=True)


if __name__ == "__main__":
    main()
