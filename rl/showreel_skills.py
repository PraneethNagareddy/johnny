"""The 9-skill showreel the owner asked for (johnny_e1), one captioned video. Run from rl/:

    ../.mjvenv/bin/python showreel_skills.py --video videos_e1/showreel_10_skills.mp4 [--only walk,push]

 1 walk forward            omni_e1t
 2 fast walk               run_e1b
 3 walk backward           omni_e1t
 4 turn in place L/R       omni_e1t
 5 curve L/R while walking omni_e1t, yaw rate stepped 0.2 -> 0.4 -> 0.6 rad/s (radius 0.75 -> 0.25 m)
 6 squat and stand back up squat_e1
 7 push recovery           omni_e1t, pushes applied by this script (arrow drawn at the push point)
 8 get up face-down / up   getup3_e1 (script + RL corrections)
 9 sit down + stand up     sit_script (crouch sit, legs out) -> lunge get-up with retries (lie back, roll, stand)
10 sidestep L/R            omni_e1t (sideways reference on the abduction joint)
"""
import sys, os, json, argparse, numpy as np, mujoco
sys.path.insert(0, ".")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "stance"))   # sit/lunge keyframe players
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from PIL import Image, ImageDraw, ImageFont
import glob

XML = "/Users/nagareddy/urdf/with-electronics/johnny_with_electronics/johnny_e1.xml"
W, H, FPS = 640, 480, 25


def newest(*runs):
    """First run in the list that has a final model (pass the newest round first)."""
    return next((r for r in runs if os.path.exists(f"{r}/final_model.zip")), runs[-1])


def latest(run):
    if os.path.exists(f"{run}/final_model.zip"):
        return f"{run}/final_model.zip", f"{run}/vecnormalize.pkl", "final"
    zs = sorted(glob.glob(f"{run}/ckpt/ppo_[0-9]*_steps.zip"), key=lambda z: int(z.split("_")[-2]))
    if not zs:
        return None
    n = zs[-1].split("ppo_")[-1].replace(".zip", "")
    return zs[-1], f"{run}/ckpt/ppo_vecnormalize_{n}.pkl", n


class Rec:
    def __init__(self):
        self.frames = []; self.r = None; self.new_seg = True
        try:
            self.font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
        except OSError:
            self.font = ImageFont.load_default()

    def grab(self, m, d, com, caption, az=135):
        if self.r is None or self.r.model is not m:
            self.r = mujoco.Renderer(m, H, W); self.cam = mujoco.MjvCamera(); mujoco.mjv_defaultFreeCamera(m, self.cam)
        # camera looks back at the robot from 45 deg off its front (3/4 view; azimuth = viewing direction), smoothed so turning/spinning reads clearly
        fv = -d.xmat[1].reshape(3, 3)[:, 1]
        head = float(np.degrees(np.arctan2(fv[1], fv[0])))
        if not hasattr(self, "az") or self.new_seg:
            self.az = head + 135.0; self.new_seg = False
        else:
            self.az += ((head + 135.0 - self.az + 180) % 360 - 180) * 0.03
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.95, self.az, -15
        self.cam.lookat[:] = com
        self.r.update_scene(d, camera=self.cam)
        im = Image.fromarray(self.r.render()); dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, W, 34], fill=(0, 0, 0)); dr.text((10, 5), caption, fill=(255, 255, 255), font=self.font)
        self.frames.append(np.asarray(im))

    def title(self, text, secs=1.2):
        self.new_seg = True
        im = Image.new("RGB", (W, H), (20, 20, 24)); dr = ImageDraw.Draw(im)
        dr.text((30, H // 2 - 14), text, fill=(255, 255, 255), font=self.font)
        self.frames += [np.asarray(im)] * int(secs * FPS)




class PushRec(Rec):
    """Rec that can draw a push arrow (world point, world force) into the scene."""
    arrow = None

    def grab(self, m, d, com, caption, az=135):
        if self.arrow is None:
            return super().grab(m, d, com, caption, az)
        # same as Rec.grab but inject the arrow geom after update_scene
        orig = self.r.update_scene if self.r is not None else None
        p, f = self.arrow
        if self.r is None or self.r.model is not m:
            self.r = mujoco.Renderer(m, H, W); self.cam = mujoco.MjvCamera(); mujoco.mjv_defaultFreeCamera(m, self.cam)
        r = self.r

        def upd(dd, camera=None):
            type(r).update_scene(r, dd, camera=camera)
            sc = r.scene
            if sc.ngeom < sc.maxgeom:
                g = sc.geoms[sc.ngeom]; tail = p - f / np.linalg.norm(f) * 0.12
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), np.array([1, 0.2, 0.1, 1], np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.008, tail, p)
                sc.ngeom += 1
        r.update_scene = upd
        try:
            super().grab(m, d, com, caption, az)
        finally:
            del r.update_scene


def load(kind, run, extra=None):
    z, pk, tag = latest(run)
    kw = json.load(open(f"{run}/config.json")); kw = kw.get("env_kwargs", kw); kw["xml_path"] = XML; kw.update(extra or {})
    if kind == "walk":
        from walk_env import WalkEnv; kw.update(max_push_bw=0.0, obs_noise=False, cmd_mix=None, episode_s=1000.0); env = WalkEnv(**kw)
    elif kind == "squat":
        from squat_env import SquatEnv; kw.update(obs_noise=False, episode_s=1000.0); env = SquatEnv(**kw)
    vn = VecNormalize.load(pk, DummyVecEnv([lambda: env])); vn.training = vn.norm_reward = False
    return env, vn, PPO.load(z, device="cpu"), tag


def policy(rec, kind, run, segs, caption, seed=7):
    """segs: (command, seconds, caption suffix[, push]) with push = (t_in_seg, direction 'front'|'back'|'left'|'right', N, s)."""
    env, vn, model, tag = load(kind, run); m, d = env.model, env.data
    if kind == "squat": env.set_depth(segs[0][0])
    vn.seed(seed); obs = vn.reset(); fell = False
    every = max(1, int(round(1 / (FPS * env.control_dt))))
    for seg in segs:
        cmd, secs, sub = seg[:3]; push = seg[3] if len(seg) > 3 else None
        if kind == "walk": env.set_command(*cmd)
        if kind == "squat": env.set_depth(cmd)
        for t in range(int(secs / env.control_dt)):
            ts = t * env.control_dt; d.xfrc_applied[env.base] = 0; rec.arrow = None
            if push and push[0] <= ts < push[0] + push[3]:
                R = d.xmat[env.base].reshape(3, 3); fwd = -R[:, 1]; fwd[2] = 0; fwd /= np.linalg.norm(fwd); left = np.cross([0, 0, 1], fwd)
                u = {"front": -fwd, "back": fwd, "left": -left, "right": left}[push[1]]   # 'front' = shove from the front (pushes it backwards)
                F = u * push[2]; d.xfrc_applied[env.base, :3] = F
                rec.arrow = (d.xipos[env.base].copy(), F)
            obs, _, done, info = vn.step(model.predict(obs, deterministic=True)[0])
            if t % every == 0 and not done[0]:
                cap = f"{caption}{sub}" + (f"   <- push {push[2]:.0f} N from the {push[1]}" if rec.arrow is not None else "")
                rec.grab(m, d, d.subtree_com[env.base], cap)
            if done[0]:
                fell = bool(info[0].get("fell", True)); print("  ENDED", run, sub, "fell" if fell else "time limit"); break
        if fell: break
    d.xfrc_applied[:] = 0; rec.arrow = None
    print(f"  {run} @{tag}: {'FELL' if fell else 'ok'}")
    return not fell


def getup(rec, run, supine_p, secs, cap, seed=7):
    from getup2_env import GetUp2Env
    z, pk, tag = latest(run)
    kw = json.load(open(f"{run}/config.json")); kw.update(retries=2, supine_p=supine_p, servo_rand=0.0, xml_path=XML)
    env = GetUp2Env(**kw); vn = VecNormalize.load(pk, DummyVecEnv([lambda: env])); vn.training = vn.norm_reward = False
    model = PPO.load(z, device="cpu"); m, d = env.model, env.data
    vn.seed(seed); obs = vn.reset(); every = max(1, int(round(1 / (FPS * env.control_dt)))); st = False
    for t in range(int(secs / env.control_dt)):
        obs, _, done, info = vn.step(model.predict(obs, deterministic=True)[0])
        if done[0]: break
        st = info[0]["standing"]
        if t % every == 0: rec.grab(m, d, d.subtree_com[env.base], cap)
    print(f"  getup {cap}: standing at end {st}")


def sit_stand(rec, seed):
    os.environ["JOHNNY_XML"] = XML
    import lunge_script as L, getup_script as g
    P = L.LungePlayer(); e = P.env; m, d = e.model, e.data
    s = json.load(open("/Users/nagareddy/PycharmProjects/johnny-rl/stance/keyframes/kneel_to_stand_e1.json")); sit = json.load(open(P.SIT_SCRIPT))
    every = max(1, int(round(1 / (FPS * e.control_dt)))); k = [0]; cap = ["Sit down (crouch, hands back, legs out)"]

    def grab(tt=None, T=None):
        k[0] += 1
        if k[0] % every == 0: rec.grab(m, d, d.subtree_com[e.base], cap[0])
    lt = P.target; P.target = lambda f: g.Player.target(P, f)
    P.reset_standing(seed); P.play(sit["frames"], sit["durs"], 2.5, grab); P.target = lt
    cap[0] = "Stand up from sitting (lie back, roll over, get up)"; t0 = d.time
    for attempt in range(3):
        if P.chest_z() > 0.5:
            P.roll_over(grab)
        P.play(s["frames"], s["durs"], 1.5, on_frame=grab)
        if P.standing():
            print(f"  sit->stand seed {seed}: stood, attempt {attempt + 1}, {d.time - t0:.1f} s"); return True
    print(f"  sit->stand seed {seed}: FAILED"); return False


def scoot(rec, seed, ncyc=4):
    """11. Docking scoot: sit, bottom-walk backward (dock), heel-pull forward (undock), stand up."""
    os.environ["JOHNNY_XML"] = XML
    import scoot_script as SC, lunge_script as L
    P = SC.ScootPlayer(); e = P.env; m, d = e.model, e.data
    every = max(1, int(round(1 / (FPS * e.control_dt)))); k = [0]; cap = ["Sit down"]

    def grab(*_):
        k[0] += 1
        if k[0] % every == 0: rec.grab(m, d, d.subtree_com[e.base], cap[0])
    back = json.load(open(SC.KEYFRAMES / "scoot_back.json")); fwd = json.load(open(SC.KEYFRAMES / "scoot_fwd.json"))
    P.seated(seed, grab)
    for nm, s_, lab in (("back", back, "Scoot BACKWARD (dock): bottom walk"), ("fwd", fwd, "Scoot FORWARD (undock): heel pull")):
        cap[0] = lab; p0 = d.xpos[e.base][:2].copy(); f = P.heading()
        P.snap.pop(-1, None); spec = mujoco.mjtState.mjSTATE_INTEGRATION
        st = np.empty(mujoco.mj_stateSize(m, spec)); mujoco.mj_getState(m, d, st, spec); P.snap[-1] = st
        r = P.scoot(s_["frames"], s_["durs"], -1, nm, ncyc, on_frame=grab, detail=True, asym=s_.get("asym", (0, 0)))
        print(f"  scoot {nm}: {r['prog_cm']:.1f} cm, lateral {r['lat_cm']:.1f} cm, yaw {r['yaw_deg']:.1f} deg, seated {r['seated']}")
    # hand the seated state to the lunge player (same model) for the stand-up
    spec = mujoco.mjtState.mjSTATE_INTEGRATION; st = np.empty(mujoco.mj_stateSize(m, spec)); mujoco.mj_getState(m, d, st, spec)
    Q = L.LungePlayer(); mq, dq = Q.env.model, Q.env.data; mujoco.mj_setState(mq, dq, st, spec); mujoco.mj_forward(mq, dq)
    s = json.load(open(str(SC.KEYFRAMES / "kneel_to_stand_e1.json"))); cap[0] = "Stand up"
    def grab2(*_):
        k[0] += 1
        if k[0] % every == 0: rec.grab(mq, dq, dq.subtree_com[Q.env.base], cap[0])
    for attempt in range(3):
        if Q.chest_z() > 0.5:
            Q.roll_over(grab2)
        Q.play(s["frames"], s["durs"], 1.5, on_frame=grab2)
        if Q.standing():
            print(f"  scoot->stand: stood, attempt {attempt + 1}"); return True
    print("  scoot->stand: FAILED"); return False


def main():
    p = argparse.ArgumentParser(); p.add_argument("--video", default="videos_e1/showreel_skills.mp4"); p.add_argument("--only", default=None)
    p.add_argument("--push-run", default="runs/omni_e1t"); p.add_argument("--side-run", default="runs/omni_e1t")
    p.add_argument("--push-bw", type=float, default=0.15); p.add_argument("--sit-seed", type=int, default=101)
    a = p.parse_args(); only = set(a.only.split(",")) if a.only else None
    want = lambda k: only is None or k in only
    omni = "runs/omni_e1t"   # one policy: walk/back/turn/curve/sidestep/push; feet never touch (min_width_w)
    rec = PushRec(); rec.title("Johnny (johnny_e1, 2.06 kg) - 10 skills, MuJoCo sim")
    if want("walk"):
        rec.title("1. Walk forward")
        policy(rec, "walk", omni, [((0, 0, 0), 1.0, ": stand"), ((0.15, 0, 0), 6, ": 0.15 m/s"), ((0, 0, 0), 1.5, ": stop")], "Walk")
    if want("run"):
        rec.title("2. Fast walk (no flight phase - not a true run)")
        policy(rec, "walk", "runs/run_e1b", [((0.35, 0, 0), 6, ": 0.33 m/s")], "Fast walk")
    if want("back"):
        rec.title("3. Walk backward")
        policy(rec, "walk", omni, [((0, 0, 0), 1.0, ": stand"), ((-0.12, 0, 0), 6, ": -0.12 m/s"), ((0, 0, 0), 1.5, ": stop")], "Backward")
    if want("turn"):
        rec.title("4. Turn in place, left then right")
        policy(rec, "walk", omni, [((0, 0, 0.6), 5, ": left 0.6 rad/s"), ((0, 0, 0), 1.0, ": stop"), ((0, 0, -0.6), 5, ": right 0.6 rad/s"), ((0, 0, 0), 1.0, ": stop")], "Turn")
    if want("curve"):
        rec.title("5. Curve left / right while walking (tighter and tighter)")
        segs = [((0.15, 0, 0.2), 3, ": left, radius 0.75 m"), ((0.15, 0, 0.4), 3, ": left, radius 0.38 m"), ((0.15, 0, 0.6), 3, ": left, radius 0.25 m"),
                ((0.15, 0, -0.2), 3, ": right, radius 0.75 m"), ((0.15, 0, -0.4), 3, ": right, radius 0.38 m"), ((0.15, 0, -0.6), 3, ": right, radius 0.25 m"),
                ((0, 0, 0), 1.5, ": stop")]
        policy(rec, "walk", omni, segs, "Curve")
    if want("squat"):
        rec.title("6. Squat down and stand back up")
        policy(rec, "squat", "runs/squat_e1", [(0.0, 1.0, ": stand"), (1.0, 3.5, ": full squat"), (0.0, 3.0, ": stand up"), (0.6, 3.0, ": half squat"), (0.0, 2.5, ": stand up")], "Squat")
    if want("push"):
        rec.title("7. Push recovery (red arrow = push)")
        pr = a.push_run; F = a.push_bw * 2.062 * 9.81
        policy(rec, "walk", pr, [((0, 0, 0), 2.0, ": standing", (0.8, "front", F, 0.15)),
                                 ((0, 0, 0), 2.0, ": standing", (0.5, "back", F, 0.15)),
                                 ((0, 0, 0), 2.0, ": standing", (0.5, "left", F, 0.15)),
                                 ((0, 0, 0), 2.0, ": standing", (0.5, "right", F, 0.15)),
                                 ((0.15, 0, 0), 2.5, ": walking", (1.0, "front", F, 0.15)),
                                 ((0.15, 0, 0), 2.5, ": walking", (1.0, "back", F, 0.15)),
                                 ((0.15, 0, 0), 2.5, ": walking", (1.0, "left", F, 0.15)),
                                 ((0.15, 0, 0), 2.5, ": walking", (1.0, "right", F, 0.15)),
                                 ((0, 0, 0), 1.5, ": stop")], "Push")
    if want("getup"):
        rec.title("8. Get up from face-down and face-up")
        g3 = "runs/getup3_e1"
        getup(rec, g3, 0.0, 9, "Get up: face-down"); getup(rec, g3, 1.0, 13, "Get up: face-up (roll over first)")
    if want("sit"):
        rec.title("9. Sit down (legs out) and stand up")
        sit_stand(rec, a.sit_seed)
    if want("side"):
        rec.title("10. Sidestep left / right")
        policy(rec, "walk", a.side_run, [((0, 0, 0), 1.0, ": stand"), ((0, 0.08, 0), 5, ": left 0.08 m/s"), ((0, 0, 0), 1.0, ": stop"),
                                         ((0, -0.08, 0), 5, ": right 0.08 m/s"), ((0, 0, 0), 1.5, ": stop")], "Sidestep")
    if want("scoot"):
        rec.title("11. Docking scoot: sit, scoot back, scoot forward, stand")
        scoot(rec, a.sit_seed)
    import imageio; imageio.mimsave(a.video, rec.frames, fps=FPS); print("wrote", a.video, len(rec.frames) / FPS, "s")


if __name__ == "__main__":
    main()
