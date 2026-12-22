"""Scripted KNEEL -> HALF-KNEEL -> STAND for Johnny (asymmetric keyframes + CEM), the human way up from the floor.

Why: the symmetric "arm throw" get-up only ever worked with descriptor2's wrong 275 g feet (real 43.5 g feet: 0.47 vs 5.8).
A person gets up without throwing anything: tall kneel -> step one foot forward (half-kneel / lunge) -> push up over the
front foot. That needs the legs to do DIFFERENT things, which getup_script.py's symmetric keyframes cannot express.

Start: tall kneel (hip -0.1, knee 1.55, ankle +0.2: knees + toes on the floor, torso upright; found by a static sweep on
johnny_e1), settled 1 s, random heading. Lead leg = left (a mirrored script works for the right).
Keyframe = 10 numbers: lead hip pitch, knee, ankle | rear hip pitch, knee, ankle | lead abduction, rear abduction
(+ = leg outward, MJCF 'hip-yaw') | arm pitch (+ = down from T-pose) | arm roll (- = hands forward).
4 free keyframes + fixed final standing frame (arms down), min-jerk blending, then held 2 s.

Score = the get-up score (getup_script.py): over the last second 2*COM_height/h0 + up_z + [only feet touch]
 - 0.5*[torso < 0.3 h0], + milestone (feet-only stance with COM > 0.5 h0 at any time) + peak(COM_height/h0 * up_z).
Stand ~ 5.8; staying kneeling ~ 1.5-2.

    python lunge_script.py --iters 60                       # -> stance/keyframes/lunge_script.json
    python lunge_script.py --play stance/keyframes/lunge_script.json --video lunge.mp4
Model: JOHNNY_XML env var.
"""
import sys, json, argparse, numpy as np, mujoco
from multiprocessing import Pool
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "rl"), str(_ROOT / "stance")]   # envs live in rl/, the other keyframe tools here
KEYFRAMES = _ROOT / "stance" / "keyframes"                       # searched keyframe scripts (json)
import getup_script as g
import sit_script as ss

KNEEL = dict(hip=-0.1, knee=1.55, ankle=0.2)
STAND = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.4, 0.0]
GUESS = dict(frames=[[-0.8, 1.57, 0.2, 0.0, 1.55, 0.2, 0.1, 0.1, 1.4, -0.5],   # weight onto the rear knee, lead thigh lifts
                     [-1.5, 1.5, 0.0, 0.1, 1.55, 0.4, 0.0, 0.0, 1.4, -1.0],    # lead foot planted in front: half-kneel
                     [-1.2, 1.4, -0.6, 0.3, 1.3, 0.6, 0.0, 0.0, 1.4, -1.6],    # shift the COM forward over the lead foot
                     [-0.6, 0.9, -0.4, -0.2, 0.8, -0.3, 0.0, 0.0, 1.4, -1.0],  # rise, rear foot comes under
                     STAND],
             durs=[1.0, 1.0, 0.8, 1.0, 1.2])
NP = len(STAND)


class LungePlayer(ss.SitPlayer):
    def __init__(self):
        super().__init__()
        e = self.env; J = e.joint_names.index
        self.lead = {k: J(f"left-{k}") for k in ("hip-pitch", "knee", "ankle-pitch")}
        self.rear = {k: J(f"right-{k}") for k in ("hip-pitch", "knee", "ankle-pitch")}
        self.abd = (J("left-hip-yaw"), J("right-hip-yaw"))   # outward: left -, right + (measured on the wide stance)
        self.arm = {"pitch": (J("left-arm-pitch"), J("right-arm-pitch")), "roll": (J("left-arm-roll"), J("right-arm-roll"))}

    def target(self, f):
        e = self.env; q = e.q_default.copy()
        for k, v in zip(("hip-pitch", "knee", "ankle-pitch"), f[0:3]): q[self.lead[k]] += v
        for k, v in zip(("hip-pitch", "knee", "ankle-pitch"), f[3:6]): q[self.rear[k]] += v
        q[self.abd[0]] -= f[6]; q[self.abd[1]] += f[7]
        q[self.arm["pitch"][0]] += f[8]; q[self.arm["pitch"][1]] -= f[8]
        q[self.arm["roll"][0]] += f[9]; q[self.arm["roll"][1]] += f[9]
        return np.clip(q, e.q_lo, e.q_hi)

    def reset_kneel(self, seed):
        e = self.env; m, d = e.model, e.data
        e.reset(seed=seed); rng = np.random.default_rng(seed)
        q = self.target([0, 0, 0, 0, 0, 0, 0, 0, 1.4, 0])
        for side in ("left", "right"):
            for k, v in (("hip-pitch", KNEEL["hip"]), ("knee", KNEEL["knee"]), ("ankle-pitch", KNEEL["ankle"])):
                q[e.joint_names.index(f"{side}-{k}")] = v
        q = np.clip(q + rng.uniform(-0.03, 0.03, e.nu), e.q_lo, e.q_hi)
        mujoco.mj_resetData(m, d); d.qpos[3:7] = ss._yaw_quat(rng.uniform(-np.pi, np.pi)); d.qpos[e.qadr] = q
        mujoco.mj_forward(m, d); d.qpos[2] -= e._lowest_vertex() - 0.002; d.ctrl[:] = q
        for _ in range(int(1.0 / m.opt.timestep)):
            e._servo_limits(); mujoco.mj_step(m, d)

    start = "kneel"

    def reset_start(self, seed):
        """kneel: tall kneel (above). prone / supine: lying face-down / face-up as in getup_env (random heading,
        +-0.2 rad tilt, joints +-0.5 rad around the rest pose, dropped from 1 cm and settled 0.4 s)."""
        if self.start == "kneel":
            return self.reset_kneel(seed)
        if self.start == "seated":
            return self.reset_seated(seed)
        if self.start == "supine_roll":
            return self.reset_supine_roll(seed)
        e = self.env; e.mode_probs = np.eye(4)[{"supine": 0, "prone": 1}[self.start]]; e.crouch_start_p = 0.0
        e.reset(seed=seed)

    SIT_SCRIPT = str(KEYFRAMES / "sit_script_sitc_e1.json")   # crouch-style sit (sit_script.py --task sitc), legs out on the battery holder

    def reset_seated(self, seed):
        """Stand, do the crouch sit-down (symmetric 6-number sit_script keyframes), then hold 1 s seated."""
        sit = json.load(open(self.SIT_SCRIPT))
        lunge_target = self.target
        self.target = lambda f: g.Player.target(self, f)          # standing reset + sit keyframes use the symmetric mapping
        try:
            self.reset_standing(seed)
            self.play(sit["frames"], sit["durs"], 1.0)
        finally:
            self.target = lunge_target

    ROLL_SCRIPT = str(KEYFRAMES / "getup_script_rollover_e1.json")   # rollover_search.py on e1: full 18-joint offsets

    def reset_supine_roll(self, seed):
        """Lie face-up, then play the roll-over (supine -> prone) and hold its last pose 1 s; the get-up keyframes
        continue from wherever that leaves the robot (the roll succeeds ~6/10 on its own)."""
        e = self.env; e.mode_probs = np.eye(4)[0]; e.crouch_start_p = 0.0; e.reset(seed=seed)
        roll = json.load(open(self.ROLL_SCRIPT))
        lunge_target = self.target
        self.target = lambda f: np.clip(e.q_default + np.asarray(f), e.q_lo, e.q_hi)
        try:
            self.play(roll["frames"], roll["durs"], 1.0)
        finally:
            self.target = lunge_target

    # ------------------------------------------------------------------ retries (face-up / failed attempts)
    def standing(self):
        e, d = self.env, self.env.data
        return d.subtree_com[e.base][2] / e.h0 > 0.85 and d.xmat[e.base][8] > 0.9

    def chest_z(self):
        """World z of the chest (robot forward = -y body axis): > 0.5 lying face-up, < -0.5 face-down."""
        return float(-self.env.data.xmat[self.env.base].reshape(3, 3)[2, 1])

    def roll_over(self, on_frame=None):
        roll = json.load(open(self.ROLL_SCRIPT)); e = self.env
        lunge_target = self.target
        self.target = lambda f: np.clip(e.q_default + np.asarray(f), e.q_lo, e.q_hi)
        try:
            self.play(roll["frames"], roll["durs"], 1.0, on_frame=on_frame)
        finally:
            self.target = lunge_target

    def getup_with_retries(self, s, seed, start, retries=2, on_frame=None):
        """Full get-up policy: (face-up -> roll over) -> get-up script; if not standing afterwards, look at how it is
        lying and try again (roll first if face-up), up to `retries` more times. Returns (stood, attempts, seconds)."""
        self.start = start; self.reset_start(seed) if start != "supine" else self.reset_supine(seed)
        d = self.env.data; t0 = d.time
        for attempt in range(retries + 1):
            if self.chest_z() > 0.5:
                self.roll_over(on_frame)
            self.play(s["frames"], s["durs"], 1.0, on_frame=on_frame)
            if self.standing():
                return True, attempt + 1, d.time - t0
        return False, retries + 1, d.time - t0

    def reset_supine(self, seed):
        e = self.env; e.mode_probs = np.eye(4)[0]; e.crouch_start_p = 0.0; e.reset(seed=seed)

    then = None   # optional fixed suffix script (--then): searched frames are an OPENING, then this script plays

    def score(self, frames, durs, seed, on_frame=None, hold_s=2.0):
        e = self.env; d = e.data
        self.reset_start(seed)
        if self.then is not None:                     # opening (searched) -> fixed get-up script (scored)
            if not self.play(frames, durs, 0.3, on_frame=on_frame):
                return -5.0
            frames, durs = self.then["frames"], self.then["durs"]
        tail, peak, milestone, step = [], [0.0], [0.0], [0]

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


def pack(fr, du, free_last=False): return np.concatenate([np.ravel(fr if free_last else fr[:-1]), du])


def unpack(v, nf, free_last=False):
    """free_last (opening search with --then): every keyframe is searched; otherwise the last one is fixed to STAND."""
    k = (nf if free_last else nf - 1) * NP
    fr = v[:k].reshape(-1, NP).tolist() + ([] if free_last else [list(STAND)])
    return fr, np.clip(v[k:], 0.2, 2.5).tolist()


_P = None


def _init(start="kneel", then=None):
    global _P; _P = LungePlayer(); _P.start = start; _P.then = json.load(open(then)) if then else None


def _score(args):
    v, seeds, nf = args; fr, du = unpack(v, nf, _P.then is not None)
    return float(np.mean([_P.score(fr, du, s) for s in seeds]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=60); p.add_argument("--pop", type=int, default=64)
    p.add_argument("--elite", type=int, default=8); p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--workers", type=int, default=8); p.add_argument("--sigma", type=float, default=0.4)
    p.add_argument("--sig-floor", type=float, default=0.1); p.add_argument("--init", default=None)
    p.add_argument("--tag", default=""); p.add_argument("--play", default=None); p.add_argument("--video", default=None)
    p.add_argument("--start", default="kneel", choices=("kneel", "prone", "supine", "seated", "supine_roll"), help="start state")
    p.add_argument("--then", default=None, help="fixed get-up script played after the searched frames (search an opening)")
    p.add_argument("--nf", type=int, default=None, help="number of searched keyframes when starting from GUESS (--then: e.g. 3)")
    p.add_argument("--retries", type=int, default=None, help="with --play: evaluate the full get-up with this many retries")
    p.add_argument("--n-eval", type=int, default=20, help="with --retries: number of starts")
    a = p.parse_args()
    if a.play:
        _init(a.start, a.then); P = _P; s = json.load(open(a.play)); out = []; r = None
        if a.video:
            r = mujoco.Renderer(P.env.model, 480, 640); cam = mujoco.MjvCamera(); mujoco.mjv_defaultFreeCamera(P.env.model, cam)
            cam.distance, cam.elevation = 0.9, -15
        def grab():
            dd = P.env.data; fv = -dd.xmat[P.env.base].reshape(3, 3)[:, 1]
            cam.azimuth = float(np.degrees(np.arctan2(fv[1], fv[0]))) + 110       # side-front view
            cam.lookat[:] = dd.subtree_com[P.env.base]; r.update_scene(dd, camera=cam); out.append(r.render().copy())
        if a.retries is not None:
            res = [P.getup_with_retries(s, 100 + k, a.start, a.retries, grab if (r and k < 2) else None) for k in range(a.n_eval)]
            st = [x for x in res if x[0]]
            print(f"start {a.start}, retries {a.retries}: stood {len(st)}/{len(res)} | attempts used {[x[1] for x in res]} | "
                  f"median time {np.median([x[2] for x in st]) if st else float('nan'):.1f} s")
        else:
          for seed in range(10):
            print(f"seed {seed}: score {P.score(s['frames'], s['durs'], 100 + seed, grab if (r and seed < 2) else None):.2f}")
        if r:
            import imageio; imageio.mimsave(a.video, out, fps=25); print("wrote", a.video)
        return
    gs = json.load(open(a.init)) if a.init else GUESS
    if a.then and not a.init:     # opening search: nf free frames ending on all fours-ish; the last frame is NOT forced to STAND
        nfo = a.nf or 3
        gs = dict(frames=[[-1.6, 1.5, 0.2, -1.6, 1.5, 0.2, 0.0, 0.0, 1.4, -1.5]] * nfo + [[-1.2, 1.55, 0.3, -1.2, 1.55, 0.3, 0.0, 0.0, 1.4, -1.0]],
                  durs=[0.8] * (nfo + 1))
    nf = len(gs["frames"])
    mu = pack(gs["frames"], gs["durs"], bool(a.then))
    sig = np.concatenate([np.full(len(mu) - len(gs["durs"]), a.sigma), np.full(len(gs["durs"]), 0.25)])
    rng = np.random.default_rng(len(a.tag) + 11); seeds = list(range(a.seeds)); best = (-9, None)
    with Pool(a.workers, initializer=_init, initargs=(a.start, a.then)) as pool:
        for it in range(a.iters):
            pop = [mu] + [mu + sig * rng.standard_normal(len(mu)) for _ in range(a.pop - 1)]
            sc = np.array(pool.map(_score, [(v, seeds, nf) for v in pop]))
            o = np.argsort(-sc); el = np.array([pop[i] for i in o[:a.elite]])
            mu, sig = el.mean(0), np.maximum(0.7 * sig + 0.3 * el.std(0), a.sig_floor)
            if sc[o[0]] > best[0]:
                best = (float(sc[o[0]]), pop[o[0]]); fr, du = unpack(best[1], nf, bool(a.then))
                json.dump(dict(score=best[0], frames=fr, durs=du, kneel=KNEEL, start=a.start), open(str(KEYFRAMES / f"lunge_script{a.tag}.json"), "w"), indent=1)
            print(f"iter {it:2d}: best {sc[o[0]]:.2f} (ever {best[0]:.2f})  elite mean {sc[o[:a.elite]].mean():.2f}  mean-vector {sc[0]:.2f}", flush=True)


if __name__ == "__main__":
    main()
