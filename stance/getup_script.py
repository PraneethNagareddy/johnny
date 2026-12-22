"""Scripted (open-loop) get-up for Johnny: keyframe player + cross-entropy search over the keyframes.

Why: every RL-from-scratch get-up (getup_v1..v5) stalled at kneeling; walking and squatting only worked once a scripted
reference motion existed for RL to correct. This finds that reference first.

A script = K keyframes of symmetric joint targets (left/right mirrored where the MJCF needs it) + segment durations.
Targets are blended with minimum-jerk interpolation, then the last frame (standing, arms down) is held for hold_s.
Keyframe parameters (radians): hip pitch (- = leg forward/flexion), knee (+ = bend), ankle pitch, arm pitch (+ = arm
down from the T-pose), arm roll (- = hand toward the chest side), elbow.

Score of a rollout (higher is better), averaged over the last second of the hold and over several start seeds:
    2 * COM height / h0  +  up_z (torso uprightness)  +  1 * [only the feet touch the floor]
    - 0.5 * [fell back / torso < 0.3 h0]
    + 1.0 * [at some point only the feet touched the floor with COM > 0.5 h0]   (milestone)
    + 1.0 * max over the whole motion of (COM height / h0 * max(up_z, 0))   (progress shaping, so partial get-ups rank)
so a perfect stand with arms down scores about 2*0.93 + 1 + 1 = 3.9; lying still scores ~0.3.

    python getup_script.py --mode prone --iters 20            # search, saves stance/keyframes/getup_script_prone.json
    python getup_script.py --mode prone --play stance/keyframes/getup_script_prone.json --video prone.mp4
"""
import sys, json, argparse, numpy as np, mujoco
from multiprocessing import Pool
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "rl"), str(_ROOT / "stance")]   # envs live in rl/, the other keyframe tools here
KEYFRAMES = _ROOT / "stance" / "keyframes"                       # searched keyframe scripts (json)
from getup_env import GetUpEnv

import os
XML = (os.environ.get("JOHNNY_XML") or "/Users/nagareddy/CLionProjects/johnny-sim/descriptor2-com-adjusted/descriptor2.xml")  # override for other models
SERVO = dict(servo_speed=4.7, joint_damping=0.64, armature=0.01, frictionloss=0.05, knee_min=0.0)
PARAMS = ("hip", "knee", "ankle", "arm_pitch", "arm_roll", "elbow")
MODES = {"supine": 0, "prone": 1}

# hand-made first guess for prone (face-down): push up with the arms, tuck the legs, shift back onto the feet, squat, stand
GUESS = {
    "prone": dict(frames=[[0.0, 0.0, 0.0, 1.4, -1.5, 0.0],     # arms under the chest
                          [-1.8, 1.5, 0.3, 1.4, -1.5, 0.0],    # tuck knees under the hips (all fours)
                          [-2.0, 0.6, -0.8, 1.4, -2.2, 0.0],   # push back onto the feet (pike)
                          [-1.2, 1.4, -0.6, 1.4, -1.0, 0.0],   # squat
                          [0.0, 0.0, 0.0, 1.4, 0.0, 0.0]],     # stand, arms down
                  durs=[0.8, 1.0, 1.0, 1.0, 1.2]),
    # pike route (fits the 90 deg knee limit): push up, straight legs + hips flexed (inverted V on hands and feet),
    # push back so the COM moves over the feet, bent-over stand, roll up
    "prone_pike": dict(frames=[[0.0, 0.0, 0.0, 1.4, -1.5, 0.0],    # arms under the chest, push up
                               [-1.6, 0.0, -0.5, 1.4, -1.6, 0.0],  # hips up: inverted V
                               [-2.0, 0.2, -0.9, 1.4, -2.2, 0.0],  # arms push back, COM over the feet
                               [-1.5, 0.3, -0.4, 1.4, -1.0, 0.0],  # bent-over stand
                               [0.0, 0.0, 0.0, 1.4, 0.0, 0.0]],
                       durs=[0.8, 1.2, 1.2, 1.2, 1.5]),
    # dynamic pike (hands are >= 11 cm off the floor in any balanced bent-over stance, so the arms must THROW the COM
    # back over the feet): push up, inverted V, fast arm shove + knee bend into the bent stance, roll up
    "prone_throw": dict(frames=[[0.0, 0.0, 0.0, 1.4, -1.5, 0.0],    # push up on the hands
                                [-2.0, 0.0, -0.3, 1.4, -1.5, 0.0],  # hips up: inverted V (hands + feet)
                                [-2.09, 1.2, -0.3, 1.4, -2.8, 0.0], # shove back + bend knees -> bent stance on the feet
                                [-1.6, 0.8, 0.0, 1.4, -1.6, 0.0],   # bent-over stand (stable in the sweep)
                                [0.0, 0.0, 0.0, 1.4, 0.0, 0.0]],
                        durs=[0.6, 0.8, 0.35, 1.0, 1.5]),
    "supine": dict(frames=[[-1.2, 0.0, 0.0, 1.4, 1.5, 0.0],    # sit-up: legs up, arms push behind
                           [-2.0, 1.5, -0.5, 1.4, 2.2, 0.0],   # fold, hands behind the hips
                           [-1.8, 1.5, -0.8, 1.4, 0.5, 0.0],   # rock forward over the feet
                           [-1.2, 1.4, -0.6, 1.4, -1.0, 0.0],  # squat
                           [0.0, 0.0, 0.0, 1.4, 0.0, 0.0]],
                   durs=[0.8, 1.0, 1.0, 1.0, 1.2]),
}


def _minjerk(x):
    x = min(max(x, 0.0), 1.0)
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


class Player:
    def __init__(self, mode, render=False):
        self.env = GetUpEnv(xml_path=XML, mode_probs=[1.0 if i == MODES[mode] else 0.0 for i in range(4)], **SERVO)
        e = self.env; J = e.joint_names.index
        self.idx = {
            "hip": [(J("left-hip-pitch"), 1), (J("right-hip-pitch"), 1)],
            "knee": [(J("left-knee"), 1), (J("right-knee"), 1)],
            "ankle": [(J("left-ankle-pitch"), 1), (J("right-ankle-pitch"), 1)],
            "arm_pitch": [(J("left-arm-pitch"), 1), (J("right-arm-pitch"), -1)],
            "arm_roll": [(J("left-arm-roll"), 1), (J("right-arm-roll"), 1)],
            "elbow": [(J("left-arm-elbow"), 1), (J("right-arm-elbow"), -1)],
        }
        m = e.model
        self.floor = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
        self.feet = set(e.feet)

    def target(self, frame):
        q = self.env.q_default.copy()
        for k, v in zip(PARAMS, frame):
            for j, s in self.idx[k]:
                q[j] += s * v
        return q

    def only_feet(self):
        m, d = self.env.model, self.env.data
        touching = False
        for c in d.contact[:d.ncon]:
            g = c.geom2 if c.geom1 in self.floor else (c.geom1 if c.geom2 in self.floor else None)
            if g is None:
                continue
            touching = True
            if m.geom_bodyid[g] not in self.feet:
                return False
        return touching

    def rollout(self, frames, durs, seed, hold_s=2.0, on_frame=None):
        e = self.env; m, d = e.model, e.data
        e.reset(seed=seed)
        start = d.qpos[e.qadr].copy()
        keys = [start] + [self.target(f) for f in frames]
        times = np.concatenate([[0.0], np.cumsum(durs)])
        T = times[-1] + hold_s
        n = int(T / e.control_dt); tail = []; peak = 0.0; milestone = 0.0
        for t in range(n):
            tt = t * e.control_dt
            i = min(int(np.searchsorted(times, tt, side="right")) - 1, len(durs) - 1)
            x = _minjerk((tt - times[i]) / durs[i]) if tt < times[-1] else 1.0
            q = keys[i] + (keys[i + 1] - keys[i]) * x if tt < times[-1] else keys[-1]
            d.ctrl[:] = np.clip(q, e.ctrl_lo, e.ctrl_hi)
            for _ in range(e.substeps):
                e._servo_limits(); mujoco.mj_step(m, d)
            if not np.isfinite(d.qpos).all():
                return -1.0
            if on_frame and t % 2 == 0:
                on_frame()
            hh = float(d.subtree_com[e.base][2] / e.h0); uz = float(d.xmat[e.base][8])
            peak = max(peak, hh * max(uz, 0.0))         # progress shaping: highest upright COM reached at any time
            if not milestone and hh > 0.5 and t % 5 == 0 and self.only_feet():
                milestone = 1.0                         # reached a feet-only stance (bent stand or squat) at some point
            if tt >= T - 1.0:
                up_z = float(d.xmat[e.base][8]); h = float(d.subtree_com[e.base][2] / e.h0)
                tail.append(2 * h + up_z + float(self.only_feet()) - 0.5 * float(h < 0.3))
        return float(np.mean(tail)) + 1.0 * peak + 1.0 * milestone


_P = None


def _init(mode):
    global _P
    _P = Player(mode)


def _score(args):
    vec, seeds = args
    frames, durs = unpack(vec)
    return float(np.mean([_P.rollout(frames, durs, s) for s in seeds]))


def pack(frames, durs):
    return np.concatenate([np.ravel(frames[:-1]), durs])     # the last frame (standing) is fixed


def unpack(vec, nf=5):
    k = (nf - 1) * len(PARAMS)
    frames = vec[:k].reshape(nf - 1, len(PARAMS)).tolist() + [[0.0, 0.0, 0.0, 1.4, 0.0, 0.0]]
    durs = np.clip(vec[k:], 0.15, 2.5).tolist()
    return frames, durs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="prone", choices=list(MODES)); p.add_argument("--iters", type=int, default=20)
    p.add_argument("--pop", type=int, default=56); p.add_argument("--elite", type=int, default=8)
    p.add_argument("--seeds", type=int, default=3); p.add_argument("--workers", type=int, default=14)
    p.add_argument("--init", default=None, help="start from a saved script json"); p.add_argument("--sigma", type=float, default=0.4)
    p.add_argument("--guess", default=None, help="key of GUESS to start from (default = --mode)")
    p.add_argument("--sig-floor", type=float, default=0.12, help="minimum search std (rad) so CEM keeps exploring")
    p.add_argument("--tag", default="")
    p.add_argument("--play", default=None); p.add_argument("--video", default=None)
    a = p.parse_args()

    if a.play:
        s = json.load(open(a.play)); P = Player(a.mode); frames_out = []
        r = None
        if a.video:
            r = mujoco.Renderer(P.env.model, 480, 640); cam = mujoco.MjvCamera(); mujoco.mjv_defaultFreeCamera(P.env.model, cam)
            cam.distance, cam.azimuth, cam.elevation = 0.9, 120, -15
            def grab():
                cam.lookat[:] = P.env.data.subtree_com[P.env.base]; r.update_scene(P.env.data, camera=cam); frames_out.append(r.render().copy())
        for seed in range(5):
            print(f"seed {seed}: score {P.rollout(s['frames'], s['durs'], 100 + seed, on_frame=grab if (r and seed < 2) else None):.2f}")
        if r:
            import imageio; imageio.mimsave(a.video, frames_out, fps=25); print("wrote", a.video)
        return

    g = json.load(open(a.init)) if a.init else GUESS[a.guess or a.mode]
    mu = pack(g["frames"], g["durs"])
    sig = np.concatenate([np.full(len(mu) - len(g["durs"]), a.sigma), np.full(len(g["durs"]), 0.25)])
    rng = np.random.default_rng(len(a.tag)); seeds = list(range(a.seeds)); best = (-9, None)
    with Pool(a.workers, initializer=_init, initargs=(a.mode,)) as pool:
        for it in range(a.iters):
            pop = [mu] + [mu + sig * rng.standard_normal(len(mu)) for _ in range(a.pop - 1)]
            sc = np.array(pool.map(_score, [(v, seeds) for v in pop]))
            order = np.argsort(-sc); elite = np.array([pop[i] for i in order[:a.elite]])
            mu, sig = elite.mean(0), np.maximum(0.7 * sig + 0.3 * elite.std(0), a.sig_floor)
            if sc[order[0]] > best[0]:
                best = (float(sc[order[0]]), pop[order[0]])
            print(f"iter {it:2d}: best {sc[order[0]]:.2f}  elite mean {sc[order[:a.elite]].mean():.2f}  mean-vector {sc[0]:.2f}", flush=True)
            frames, durs = unpack(best[1])
            json.dump(dict(mode=a.mode, score=best[0], frames=frames, durs=durs), open(str(KEYFRAMES / f"getup_script_{a.mode}{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
