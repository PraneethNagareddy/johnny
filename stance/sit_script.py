"""Scripted (open-loop) SIT DOWN and SIT -> STAND for Johnny: keyframe player + CEM search (same machinery as getup_script).

"Sit" = sitting on the floor like a person on the ground: bottom (pelvis / battery holder / hip brackets) on the
floor, knees bent, both feet flat on the floor, torso upright, hands off the floor - and it STAYS there (held 2.5 s).
"Stand" starts from where the best sit script ends and must get onto the feet with the torso upright.

Keyframes are symmetric (left/right mirrored): hip pitch (- = flexion), knee (+ = bend), ankle pitch, arm pitch
(+ = down from the T-pose), arm roll (- = hand forward), elbow. Targets are blended min-jerk between keyframes.

SIT score (higher is better), averaged over the last 1.5 s of the hold and over start seeds:
    2.0 * up_z                       torso upright (1 = vertical); seated people sit up straight
  + 1.5 * [seat on floor]            some pelvis-region body (base_link, battery holder, hip brackets) touches the floor
  + 0.5 * [both feet on floor]       knees-up sitting, feet planted (also what makes standing up again possible)
  - 1.0 * [arm/hand on floor]        hands off the floor (no propping)
  - 2.0 * [toppled, up_z < 0.5]      fell back/sideways instead of sitting
  - 0.5 * mean |COM velocity| (m/s)  stays still once seated
and once per rollout:
  - 2.0 * max(0, peak downward COM speed - 0.35 m/s)   gentle: lower into the sit, don't drop onto the battery holder
Perfect sit ~ 2*0.95 + 1.5 + 0.5 = 3.9.

STAND score = the get-up score (getup_script.py): over the last second 2*COM_height/h0 + up_z + [only feet touch]
  - 0.5*[torso < 0.3 h0], + milestone (feet-only stance with COM > 0.5 h0 at any time) + peak(COM_height/h0 * up_z).
Perfect stand ~ 3.9 + ~1.9 = 5.8.

    python sit_script.py --task sit --iters 40                     # -> stance/keyframes/sit_script_sit.json
    python sit_script.py --task stand --sit stance/keyframes/sit_script_sit.json --iters 60   # -> stance/keyframes/sit_script_stand.json
    python sit_script.py --task sit --play stance/keyframes/sit_script_sit.json --video sit.mp4
    python sit_script.py --task stand --sit stance/keyframes/sit_script_sit.json --play stance/keyframes/sit_script_stand.json --video stand.mp4
Model: JOHNNY_XML env var (as getup_script.py), default descriptor2.
"""
import sys, json, argparse, numpy as np, mujoco
from multiprocessing import Pool
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "rl"), str(_ROOT / "stance")]   # envs live in rl/, the other keyframe tools here
KEYFRAMES = _ROOT / "stance" / "keyframes"                       # searched keyframe scripts (json)
import getup_script as g

ARMS_DOWN = [0.0, 0.0, 0.0, 1.4, 0.0, 0.0]
import os
GENTLE_W = float(os.environ.get("SIT_GENTLE_W", "2.0"))   # weight of the hard-landing penalty (per m/s above 0.35)
GUESS = {
    "sit": dict(frames=[[-0.5, 1.0, -0.5, 1.4, -1.0, 0.0],    # squat down, arms reach forward (counterweight)
                        [-0.9, 1.5, -0.6, 1.4, -1.4, 0.0],    # deep squat
                        [-1.2, 1.5, -0.2, 1.4, -1.2, 0.0],    # let the hips go back and down onto the floor
                        [-1.3, 1.3, 0.1, 1.4, -0.6, 0.0]],    # seated: knees up, feet flat, torso up
                durs=[1.0, 1.0, 0.8, 1.0]),
    # sitc = human-style sit: crouch, hands down for support, lower the hips, slide the feet out (legs stretched)
    "sitc": dict(frames=[[-0.56, 1.4, -0.84, 1.4, -1.2, 0.0],  # balanced crouch (holds statically on e1)
                         [-0.7, 1.5, -0.8, 1.4, 0.6, 0.0],    # deep crouch, hands reach back/down to the floor
                         [-1.3, 1.5, -0.3, 1.4, 0.8, 0.0],    # hips down onto the floor behind the feet, hands support
                         [-1.5, 0.8, 0.2, 1.4, 0.6, 0.0],     # slide the feet out
                         [-1.5, 0.2, 0.3, 1.4, 0.3, 0.0]],    # seated, legs stretched out, torso up
                 durs=[1.0, 0.8, 1.0, 1.0, 1.0]),
    "stand": dict(frames=[[-1.6, 1.5, -0.4, 1.4, -2.0, 0.0],  # lean forward, arms reach far forward
                          [-1.4, 1.5, -0.8, 1.4, -2.4, 0.0],  # rock the COM over the feet (arms throw)
                          [-0.8, 1.3, -0.6, 1.4, -1.4, 0.0],  # deep squat on the feet
                          ARMS_DOWN],                         # stand, arms down (fixed)
                  durs=[0.8, 0.4, 1.0, 1.5]),
}


class SitPlayer(g.Player):
    def __init__(self):
        super().__init__("prone")
        m = self.env.model
        seat_kw = ("base_link", "Battery", "hip")
        arm_kw = ("shoulder", "elbow", "eblow")
        self.seat_bodies = {b for b in range(m.nbody) if any(k in m.body(b).name for k in seat_kw)}
        self.arm_bodies = {b for b in range(m.nbody) if any(k in m.body(b).name for k in arm_kw)}

    def floor_bodies(self):
        m, d = self.env.model, self.env.data
        out = set()
        for c in d.contact[:d.ncon]:
            gg = c.geom2 if c.geom1 in self.floor else (c.geom1 if c.geom2 in self.floor else None)
            if gg is not None:
                out.add(int(m.geom_bodyid[gg]))
        return out

    def reset_standing(self, seed):
        """Standing, arms down, small joint noise + random heading; settled 0.4 s."""
        e = self.env; m, d = e.model, e.data
        e.reset(seed=seed)
        rng = np.random.default_rng(seed)
        q = np.clip(self.target(ARMS_DOWN) + rng.uniform(-0.03, 0.03, e.nu), e.q_lo, e.q_hi)
        mujoco.mj_resetData(m, d)
        d.qpos[3:7] = _yaw_quat(rng.uniform(-np.pi, np.pi))
        d.qpos[e.qadr] = q
        mujoco.mj_forward(m, d)
        d.qpos[2] -= e._lowest_vertex() - 0.002
        d.ctrl[:] = q
        for _ in range(int(0.4 / m.opt.timestep)):
            e._servo_limits(); mujoco.mj_step(m, d)

    def play(self, frames, durs, hold_s, per_step=None, on_frame=None):
        """Min-jerk through the keyframes from the CURRENT joint state, then hold the last frame."""
        e = self.env; m, d = e.model, e.data
        keys = [d.qpos[e.qadr].copy()] + [self.target(f) for f in frames]
        times = np.concatenate([[0.0], np.cumsum(durs)])
        T = times[-1] + hold_s
        for t in range(int(T / e.control_dt)):
            tt = t * e.control_dt
            i = min(int(np.searchsorted(times, tt, side="right")) - 1, len(durs) - 1)
            x = g._minjerk((tt - times[i]) / durs[i]) if tt < times[-1] else 1.0
            q = keys[i] + (keys[i + 1] - keys[i]) * x if tt < times[-1] else keys[-1]
            d.ctrl[:] = np.clip(q, e.ctrl_lo, e.ctrl_hi)
            for _ in range(e.substeps):
                e._servo_limits(); mujoco.mj_step(m, d)
            if not np.isfinite(d.qpos).all():
                return False
            if on_frame and t % 2 == 0:
                on_frame()
            if per_step:
                per_step(tt, T)
        return True

    # ---------------------------------------------------------------- scores
    def score_sit(self, frames, durs, seed, on_frame=None, hold_s=2.5, natural=False):
        """natural=True (task sitc): the human-style sit the owner asked for. Extra terms:
          - 10 * max(0, max backward lean - 0.45)  backward lean = robot forward axis pointing up (0.45 ~ 27 deg back),
                                                   taken over the WHOLE motion -> no lying back and sitting up again
          - 10 * max(0, 0.5 - min up_z)            torso never goes below 60 deg from vertical (v1 of this score was
                                                   hacked: it lay on its back + elbows for 5 s, then flipped up)
          + 1.0 * fraction of the transition (before the hold) with a hand/forearm on the floor WHILE up_z > 0.6
          + 0.5 * clip(1 - mean knee / 1.2, 0, 1) in the hold      legs stretched out
          hands on the floor while seated are allowed (no arm penalty)."""
        e = self.env; d = e.data
        self.reset_standing(seed)
        tail, peak_down, back, hands, minup = [], [0.0], [-1.0], [0, 0], [1.0]
        prev = [d.subtree_com[e.base].copy()]
        knees = [e.qadr[e.joint_names.index(f"{sd}-knee")] for sd in ("left", "right")]

        def per_step(tt, T):
            com = d.subtree_com[e.base].copy(); v = (com - prev[0]) / e.control_dt; prev[0] = com
            peak_down[0] = max(peak_down[0], -v[2])
            back[0] = max(back[0], -float(d.xmat[e.base][7]))          # forward axis = -y body axis; >0 = leaning back
            minup[0] = min(minup[0], float(d.xmat[e.base][8]))
            if natural and tt < T - hold_s:
                hands[0] += 1; hands[1] += bool(self.floor_bodies() & self.arm_bodies) and d.xmat[e.base][8] > 0.6
            if tt >= T - 1.5:
                fb = self.floor_bodies(); up = float(d.xmat[e.base][8])
                seat = bool(fb & self.seat_bodies); feet = all(f in fb for f in e.feet); arm = bool(fb & self.arm_bodies)
                r = 2.0 * up + 1.5 * seat + 0.5 * feet - 2.0 * (up < 0.5) - 0.5 * np.linalg.norm(v)
                if natural:
                    r += 0.5 * float(np.clip(1 - np.mean(d.qpos[knees]) / 1.2, 0, 1))
                else:
                    r -= 1.0 * arm
                tail.append(r)
        if not self.play(frames, durs, hold_s, per_step, on_frame):
            return -5.0
        sc = float(np.mean(tail)) - GENTLE_W * max(0.0, peak_down[0] - 0.35)
        if natural:
            sc += -10.0 * max(0.0, back[0] - 0.45) - 10.0 * max(0.0, 0.5 - minup[0]) + 1.0 * hands[1] / max(hands[0], 1)
        return sc

    def score_stand(self, sit, frames, durs, seed, on_frame=None, hold_s=2.0):
        e = self.env; d = e.data
        self.reset_standing(seed)
        if not self.play(sit["frames"], sit["durs"], 1.0, on_frame=on_frame):    # sit down, 1 s seated
            return -5.0
        tail, peak, milestone = [], [0.0], [0.0]
        step = [0]

        def per_step(tt, T):
            hh = float(d.subtree_com[e.base][2] / e.h0); uz = float(d.xmat[e.base][8])
            peak[0] = max(peak[0], hh * max(uz, 0.0)); step[0] += 1
            if not milestone[0] and hh > 0.5 and step[0] % 5 == 0 and self.only_feet():
                milestone[0] = 1.0
            if tt >= T - 1.0:
                tail.append(2 * hh + uz + float(self.only_feet()) - 0.5 * float(hh < 0.3))
        if not self.play(frames, durs, hold_s, per_step, on_frame):
            return -5.0
        return float(np.mean(tail)) + peak[0] + milestone[0]


def _yaw_quat(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def pack(frames, durs, free_last):
    fr = frames if free_last else frames[:-1]
    return np.concatenate([np.ravel(fr), durs])


def unpack(vec, nf, free_last, last=ARMS_DOWN):
    k = (nf if free_last else nf - 1) * len(g.PARAMS)
    frames = vec[:k].reshape(-1, len(g.PARAMS)).tolist()
    if not free_last:
        frames = frames + [list(last)]
    durs = np.clip(vec[k:], 0.2, 2.5).tolist()
    return frames, durs


_P = None; _SIT = None


def _init(sit_path):
    global _P, _SIT
    _P = SitPlayer(); _SIT = json.load(open(sit_path)) if sit_path else None


def _score(args):
    vec, seeds, task, nf = args
    fr, du = unpack(vec, nf, task in ("sit", "sitc"))
    if task in ("sit", "sitc"):
        return float(np.mean([_P.score_sit(fr, du, s, natural=task == "sitc") for s in seeds]))
    return float(np.mean([_P.score_stand(_SIT, fr, du, s) for s in seeds]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=("sit", "sitc", "stand"), default="sit")
    p.add_argument("--sit", default=None, help="sit script json (start state for --task stand)")
    p.add_argument("--iters", type=int, default=40); p.add_argument("--pop", type=int, default=56)
    p.add_argument("--elite", type=int, default=8); p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--workers", type=int, default=8); p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument("--sig-floor", type=float, default=0.08); p.add_argument("--init", default=None)
    p.add_argument("--tag", default=""); p.add_argument("--play", default=None); p.add_argument("--video", default=None)
    a = p.parse_args()
    if a.task == "stand" and not a.sit:
        p.error("--task stand needs --sit <sit script json>")

    if a.play:
        _init(a.sit); P = _P; s = json.load(open(a.play)); out = []; r = None
        if a.video:
            r = mujoco.Renderer(P.env.model, 480, 640); cam = mujoco.MjvCamera(); mujoco.mjv_defaultFreeCamera(P.env.model, cam)
            cam.distance, cam.azimuth, cam.elevation = 0.9, 120, -15
        def grab():
            cam.lookat[:] = P.env.data.subtree_com[P.env.base]; r.update_scene(P.env.data, camera=cam); out.append(r.render().copy())
        for seed in range(10):
            f = grab if (r and seed < 2) else None
            sc = P.score_sit(s["frames"], s["durs"], 100 + seed, f, natural=a.task == "sitc") if a.task in ("sit", "sitc") else \
                 P.score_stand(_SIT, s["frames"], s["durs"], 100 + seed, f)
            print(f"seed {seed}: score {sc:.2f}")
        if r:
            import imageio; imageio.mimsave(a.video, out, fps=25); print("wrote", a.video)
        return

    gs = json.load(open(a.init)) if a.init else GUESS[a.task]
    nf = len(gs["frames"]); free_last = a.task in ("sit", "sitc")
    mu = pack(gs["frames"], gs["durs"], free_last)
    sig = np.concatenate([np.full(len(mu) - len(gs["durs"]), a.sigma), np.full(len(gs["durs"]), 0.2)])
    rng = np.random.default_rng(len(a.tag) + 7); seeds = list(range(a.seeds)); best = (-9, None)
    with Pool(a.workers, initializer=_init, initargs=(a.sit,)) as pool:
        for it in range(a.iters):
            pop = [mu] + [mu + sig * rng.standard_normal(len(mu)) for _ in range(a.pop - 1)]
            sc = np.array(pool.map(_score, [(v, seeds, a.task, nf) for v in pop]))
            o = np.argsort(-sc); el = np.array([pop[i] for i in o[:a.elite]])
            mu, sig = el.mean(0), np.maximum(0.7 * sig + 0.3 * el.std(0), a.sig_floor)
            if sc[o[0]] > best[0]:
                best = (float(sc[o[0]]), pop[o[0]])
                fr, du = unpack(best[1], nf, free_last)
                json.dump(dict(task=a.task, score=best[0], frames=fr, durs=du, sit=a.sit), open(str(KEYFRAMES / f"sit_script_{a.task}{a.tag}.json"), "w"), indent=1)
            print(f"iter {it:2d}: best {sc[o[0]]:.2f} (ever {best[0]:.2f})  elite mean {sc[o[:a.elite]].mean():.2f}  mean-vector {sc[0]:.2f}", flush=True)


if __name__ == "__main__":
    main()
