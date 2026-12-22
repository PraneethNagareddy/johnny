"""Search a scripted roll-over from supine (face-up) to prone (face-down) for Johnny, then chain the prone get-up.

Keyframes here are FULL 18-joint offsets from the rest pose (asymmetric: rolling needs one arm/leg to lead).
Score (higher is better): prone-ness = -(robot forward axis . world up) averaged over the last 0.5 s after the frames
(1 = chest facing the floor), - 0.3 * [it ends on a side, |prone-ness| < 0.5].
After the search, --chain runs  roll-over -> prone get-up script  from supine starts and reports how many stand.

    python rollover_search.py --iters 60                         # saves stance/keyframes/getup_script_rollover.json
    python rollover_search.py --chain stance/keyframes/getup_script_prone_t22.json [--video supine.mp4]
"""
import sys, json, argparse, numpy as np, mujoco
from multiprocessing import Pool
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "rl"), str(_ROOT / "stance")]   # envs live in rl/, the other keyframe tools here
KEYFRAMES = _ROOT / "stance" / "keyframes"                       # searched keyframe scripts (json)
import getup_script as g

NF, HOLD = 3, 1.0
RELAX = 0.8


def rollout(P, frames, durs, seed, after=None, on_frame=None):
    e = P.env; m, d = e.model, e.data
    e.reset(seed=seed)
    keys = [d.qpos[e.qadr].copy()] + [e.q_default + np.asarray(f) for f in frames]
    times = np.concatenate([[0.0], np.cumsum(durs)])
    vals = []
    for t in range(int((times[-1] + HOLD) / e.control_dt)):
        tt = t * e.control_dt
        if tt < times[-1]:
            i = min(int(np.searchsorted(times, tt, side="right")) - 1, len(durs) - 1)
            q = keys[i] + (keys[i + 1] - keys[i]) * g._minjerk((tt - times[i]) / durs[i])
        else:
            q = keys[-1]
        d.ctrl[:] = np.clip(q, e.ctrl_lo, e.ctrl_hi)
        for _ in range(e.substeps):
            e._servo_limits(); mujoco.mj_step(m, d)
        if on_frame and t % 2 == 0:
            on_frame()
        if tt >= times[-1] + HOLD - 0.5:
            R = d.xmat[e.base].reshape(3, 3)
            vals.append(-float((R @ e.axis_fb)[2]))       # forward (chest) axis pointing down = prone
    p = float(np.mean(vals))
    if after is not None:                                 # chain: continue with the prone get-up from this state
        return p, after_getup(P, after, on_frame)
    return p - 0.3 * float(abs(p) < 0.5)


def after_getup(P, s, on_frame):
    """Run the symmetric prone get-up script from the current state (no reset)."""
    e = P.env; m, d = e.model, e.data
    # relax to the rest pose first (relax_s): the prone script was found from relaxed prone sprawls, not from the
    # roll-over's last pose
    keys = [d.qpos[e.qadr].copy()] + [P.target(f) for f in s["frames"]]
    durs = list(s["durs"])
    times = np.concatenate([[0.0], np.cumsum(durs)])
    tail, peak, mile = [], 0.0, 0.0
    for t in range(int((times[-1] + 2.0) / e.control_dt)):
        tt = t * e.control_dt
        if tt < times[-1]:
            i = min(int(np.searchsorted(times, tt, side="right")) - 1, len(durs) - 1)
            q = keys[i] + (keys[i + 1] - keys[i]) * g._minjerk((tt - times[i]) / durs[i])
        else:
            q = keys[-1]
        d.ctrl[:] = np.clip(q, e.ctrl_lo, e.ctrl_hi)
        for _ in range(e.substeps):
            e._servo_limits(); mujoco.mj_step(m, d)
        if on_frame and t % 2 == 0:
            on_frame()
        hh = float(d.subtree_com[e.base][2] / e.h0); uz = float(d.xmat[e.base][8])
        peak = max(peak, hh * max(uz, 0.0))
        if not mile and hh > 0.5 and t % 5 == 0 and P.only_feet():
            mile = 1.0
        if tt >= times[-1] + 1.0:
            tail.append(2 * hh + uz + float(P.only_feet()) - 0.5 * float(hh < 0.3))
    h = float(d.subtree_com[e.base][2] / e.h0); up = float(d.xmat[e.base][8])
    return (h > 0.85 and up > 0.9), float(np.mean(tail)) + peak + mile


_P = None


def _init():
    global _P
    _P = g.Player("supine")
    global _LIM
    _LIM = offset_limits(_P.env)
    _P.env.axis_fb = np.asarray(_P.env.axis_f, dtype=float)   # robot forward axis, base frame


def offset_limits(e):
    """Human-plausible offsets: the first search twisted the legs 130-180 deg about the vertical hip axis (MJCF allows +-pi).
    Legs +-0.8 rad (hip pitch -2.0..0.5, knee 0..1.5, abduction = full range), arms +-2.0 rad."""
    lo, hi = np.full(e.nu, -0.8), np.full(e.nu, 0.8)
    for i, n in enumerate(e.joint_names):
        if "arm" in n:
            lo[i], hi[i] = -2.0, 2.0
        elif "hip-pitch" in n:
            lo[i], hi[i] = -2.0, 0.5
        elif "knee" in n:
            lo[i], hi[i] = 0.0, 1.5
        elif "hip-yaw" in n:            # MJCF 'hip-yaw' = real hip roll (abduction): full servo range, needed to roll
            lo[i], hi[i] = e.ctrl_lo[i] - e.q_default[i], e.ctrl_hi[i] - e.q_default[i]
    return lo, hi


def unpack(v, nu):
    """NF searched frames + a final relax frame (rest pose, face-down) so the get-up always starts the same way.
    NF + 1 durations."""
    lo, hi = _LIM
    fr = np.clip(v[:NF * nu].reshape(NF, nu), lo, hi).tolist() + [[0.0] * nu]
    return fr, np.clip(v[NF * nu:], 0.2, 2.0).tolist()


_LIM = None


def _score_chain(args):
    v, seeds = args
    fr, du = g.unpack(v)
    up = dict(frames=fr, durs=du)
    return float(np.mean([rollout(_P, _ROLL["frames"], _ROLL["durs"], s, after=up)[1][1] for s in seeds]))


_ROLL = None


def _init_chain():
    global _ROLL
    _init(); _ROLL = json.load(open(str(KEYFRAMES / "getup_script_rollover.json")))


def _score(args):
    v, seeds = args
    fr, du = unpack(v, _P.env.nu)
    return float(np.mean([rollout(_P, fr, du, s) for s in seeds]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=60); p.add_argument("--pop", type=int, default=96)
    p.add_argument("--elite", type=int, default=10); p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--workers", type=int, default=14); p.add_argument("--chain", default=None); p.add_argument("--video", default=None)
    p.add_argument("--n", type=int, default=30); p.add_argument("--roll", default=str(KEYFRAMES / "getup_script_rollover.json"), help="roll-over script for --chain")
    p.add_argument("--search-getup", default=None, help="CEM the symmetric get-up script on roll-over end states, from this json")
    a = p.parse_args()
    if a.chain:
        _init(); P = _P; s = json.load(open(a.roll)); up = json.load(open(a.chain))
        fr_out = []; r = None
        if a.video:
            r = mujoco.Renderer(P.env.model, 480, 640); cam = mujoco.MjvCamera(); mujoco.mjv_defaultFreeCamera(P.env.model, cam)
            cam.distance, cam.azimuth, cam.elevation = 0.9, 120, -15
        ok = 0
        for k in range(a.n):
            def grab():
                cam.lookat[:] = P.env.data.subtree_com[P.env.base]; r.update_scene(P.env.data, camera=cam); fr_out.append(r.render().copy())
            pr, (stood, _) = rollout(P, s["frames"], s["durs"], 200 + k, after=up, on_frame=grab if (r and k < 2) else None)
            ok += stood
            print(f"start {k}: prone-ness after roll {pr:+.2f}  stood {stood}")
        print(f"supine -> roll -> get up: stood {ok}/{a.n}")
        if r:
            import imageio; imageio.mimsave(a.video, fr_out, fps=25); print("wrote", a.video)
        return
    if a.search_getup:
        s0 = json.load(open(a.search_getup)); mu = g.pack(s0["frames"], s0["durs"])
        sig = np.concatenate([np.full(len(mu) - len(s0["durs"]), 0.2), np.full(len(s0["durs"]), 0.1)])
        rng = np.random.default_rng(1); best = (-9, None)
        with Pool(a.workers, initializer=_init_chain) as pool:
            for it in range(a.iters):
                pop = [mu] + [mu + sig * rng.standard_normal(len(mu)) for _ in range(a.pop - 1)]
                sc = np.array(pool.map(_score_chain, [(v, list(range(a.seeds))) for v in pop]))
                o = np.argsort(-sc); el = np.array([pop[i] for i in o[:a.elite]])
                mu, sig = el.mean(0), np.maximum(0.7 * sig + 0.3 * el.std(0), 0.08)
                if sc[o[0]] > best[0]:
                    best = (float(sc[o[0]]), pop[o[0]]); fr, du = g.unpack(best[1])
                    json.dump(dict(mode="after_rollover", score=best[0], frames=fr, durs=du),
                              open(str(KEYFRAMES / "getup_script_prone_chain.json"), "w"), indent=1)
                print(f"iter {it:2d}: best {sc[o[0]]:.2f} (ever {best[0]:.2f})  elite mean {sc[o[:a.elite]].mean():.2f}", flush=True)
        return
    nu = 18
    _init()                     # main process needs the offset limits too (for saving the best script)
    # first guess: right arm swings across the chest, left leg crosses over (hip flex + true-roll via MJCF 'hip-yaw')
    mu = np.zeros(NF * nu + NF + 1); mu[NF * nu:] = [0.6, 0.6, 0.8, 0.8]
    sig = np.concatenate([np.full(NF * nu, 1.0), np.full(NF + 1, 0.25)])
    rng = np.random.default_rng(0); seeds = list(range(a.seeds)); best = (-9, None)
    with Pool(a.workers, initializer=_init) as pool:
        for it in range(a.iters):
            pop = [mu] + [mu + sig * rng.standard_normal(len(mu)) for _ in range(a.pop - 1)]
            sc = np.array(pool.map(_score, [(v, seeds) for v in pop]))
            o = np.argsort(-sc); el = np.array([pop[i] for i in o[:a.elite]])
            mu, sig = el.mean(0), np.maximum(0.7 * sig + 0.3 * el.std(0), 0.12)
            if sc[o[0]] > best[0]:
                best = (float(sc[o[0]]), pop[o[0]])
                fr, du = unpack(best[1], nu)
                json.dump(dict(score=best[0], frames=fr, durs=du), open(str(KEYFRAMES / "getup_script_rollover.json"), "w"), indent=1)
            print(f"iter {it:2d}: best {sc[o[0]]:.2f} (ever {best[0]:.2f})  elite mean {sc[o[:a.elite]].mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
