"""Get up from lying (face-up or face-down) = scripted keyframe REFERENCE + learned RESIDUAL (written fresh, 29 Oct).

Why this design: every RL-from-scratch get-up (getup_v1..v5, getup_env.py) stalled at kneeling. Walking and squatting
only worked once a scripted reference existed. The references here were found by search in sim (open-loop, no policy):
  * prone (face-down), getup_script.py:  push up -> hands + feet -> arms swing to THROW the COM over the feet (the arms
    are too short to keep hand support in any balanced bent-over pose) -> bent stance -> roll up.  30/30 open-loop.
  * supine (face-up), rollover_search.py: roll onto the front (one leg/arm swings across), relax to the rest pose,
    then the prone script.  27/30 open-loop.
The policy adds a small correction (residual) to the reference joint targets to make it robust and smooth.

Reference: keys = [joint pose at the start] + script keyframes, blended with minimum-jerk; after the last key the
standing pose (arms down) is held. Observation (80) = base 60 (gravity, gyro, joint pos err, joint vel, prev action)
+ reference joint offsets (18) + [progress through the script 0..1, face-up flag].

Reward per 0.02 s step:
  + pose_w  * exp(-sum (q - q_ref)^2 / 0.5^2)            follow the reference (residual is for balance, not style)
  + rise_w  * h * max(up_z, 0)                           h = COM height / standing height; dense "be up" signal
  + after the script ends: stand_w * [standing] + 1.0 * exp(-(tilt / 0.15)^2) + 1.0 * exp(-(COM-over-feet / 2 cm)^2)
      standing = only feet on the floor (lowest point < 4 mm), up_z > 0.9, h > 0.85
  - action rate / acceleration (smoothness), - 0.001 * sum qdot^2, - energy_w * sum |tau * qdot| (W), - 0.01 * sum (tau/limit)^2
  - 2 * [any joint faster than 6 rad/s]                  (servo no-load speed is 4.7 rad/s: no flailing)
"""
import json
import numpy as np
import mujoco
from gymnasium import spaces

from getup_env import GetUpEnv
from humanoid_env import DEFAULT_XML, PushRecoveryEnv


def _minjerk(x):
    x = float(np.clip(x, 0.0, 1.0))
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


SYM = ("hip", "knee", "ankle", "arm_pitch", "arm_roll", "elbow")


class GetUp2Env(GetUpEnv):
    def __init__(self, xml_path=DEFAULT_XML, prone_script="/Users/nagareddy/PycharmProjects/johnny-rl/stance/keyframes/getup_script_prone_t22.json",
                 rollover_script="/Users/nagareddy/PycharmProjects/johnny-rl/stance/keyframes/getup_script_rollover.json", supine_p=0.5, side_p=0.0, hold_s=3.0,
                 pose_w=2.0, rise_w=1.0, stand_w=3.0, energy_w=0.01, res_scale=0.3, res_scale_arm=0.5, retries=0,
                 script_kind="sym", servo_rand=0.0, **kw):
        # script_kind: "sym" = getup_script.py keyframes (6 symmetric numbers); "lunge" = lunge_script.py keyframes (10
        #   numbers: lead/rear leg hip, knee, ankle, abductions, arm pitch, arm roll) - the asymmetric sideways get-up
        #   that works on the real-foot model (kneel_to_stand_e1.json: face-down 58/60 open-loop).
        # servo_rand: per episode, scale kp, joint damping, armature, gear friction and the torque limit of every servo
        #   by U(1 - r, 1 + r) - the servo model is not identified on a real STS3215, so the policy must not depend on it.
        kw.setdefault("action_rate_w", 1.0)
        kw.setdefault("action_accel_w", 0.5)
        # side_p: fraction of starts lying on the left/right side (split evenly); the rest face-up/face-down by supine_p
        sp = (1 - side_p)
        super().__init__(xml_path=xml_path, mode_probs=(sp * supine_p, sp * (1 - supine_p), side_p / 2, side_p / 2), **kw)
        self.prone = json.load(open(prone_script))
        self.script_kind, self.servo_rand = script_kind, servo_rand
        self.roll = json.load(open(rollover_script))
        self.hold_s, self.pose_w, self.rise_w, self.stand_w, self.energy_w2 = hold_s, pose_w, rise_w, stand_w, energy_w
        J = self.joint_names.index
        self.sym = {"hip": [(J("left-hip-pitch"), 1), (J("right-hip-pitch"), 1)],
                    "knee": [(J("left-knee"), 1), (J("right-knee"), 1)],
                    "ankle": [(J("left-ankle-pitch"), 1), (J("right-ankle-pitch"), 1)],
                    "arm_pitch": [(J("left-arm-pitch"), 1), (J("right-arm-pitch"), -1)],
                    "arm_roll": [(J("left-arm-roll"), 1), (J("right-arm-roll"), 1)],
                    "elbow": [(J("left-arm-elbow"), 1), (J("right-arm-elbow"), -1)]}
        # residual scale (rad per unit action): small - the reference does the motion
        self.lng = {"lead": [J(f"left-{k}") for k in ("hip-pitch", "knee", "ankle-pitch")],
                    "rear": [J(f"right-{k}") for k in ("hip-pitch", "knee", "ankle-pitch")],
                    "abd": (J("left-hip-yaw"), J("right-hip-yaw")),
                    "pitch": (J("left-arm-pitch"), J("right-arm-pitch")), "roll": (J("left-arm-roll"), J("right-arm-roll"))}
        m0 = self.model
        self._srv0 = dict(kp=m0.actuator_gainprm[:, 0].copy(), bias=m0.actuator_biasprm[:, 1].copy(),
                          damp=m0.dof_damping[self.dadr].copy(), arm=m0.dof_armature[self.dadr].copy(),
                          fric=m0.dof_frictionloss[self.dadr].copy(), fr=self.fr0.copy())
        self.res = np.full(self.nu, res_scale)
        self.res[self.arm_idx] = res_scale_arm
        m = self.model
        self.floor = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
        self.retries = retries
        self.observation_space = spaces.Box(-np.inf, np.inf, (60 + self.nu + 2,), np.float32)

    def _sym_target(self, f):
        q = self.q_default.copy()
        for k, v in zip(SYM, f):
            for j, s in self.sym[k]:
                q[j] += s * v
        return q

    def _lunge_target(self, f):
        """Same mapping as lunge_script.LungePlayer.target (abduction: + = leg outward; left is mirrored)."""
        q = self.q_default.copy(); L = self.lng
        for j, v in zip(L["lead"], f[0:3]): q[j] += v
        for j, v in zip(L["rear"], f[3:6]): q[j] += v
        q[L["abd"][0]] -= f[6]; q[L["abd"][1]] += f[7]
        q[L["pitch"][0]] += f[8]; q[L["pitch"][1]] -= f[8]; q[L["roll"][0]] += f[9]; q[L["roll"][1]] += f[9]
        # clip each KEYFRAME to the joint range before blending, exactly as lunge_script does: these keyframes contain
        # out-of-range values (e.g. hip -3.17), and clipping only the blended target changes the timing of the motion
        return np.clip(q, self.q_lo, self.q_hi)

    def _frame_target(self, f):
        return self._lunge_target(f) if self.script_kind == "lunge" else self._sym_target(f)

    def _randomize_servos(self):
        m, r, b = self.model, self.servo_rand, self._srv0
        if r <= 0:
            return
        u = lambda: self.np_random.uniform(1 - r, 1 + r, self.nu)
        k = b["kp"] * u(); m.actuator_gainprm[:, 0] = k; m.actuator_biasprm[:, 1] = b["bias"] * (k / b["kp"])
        m.dof_damping[self.dadr] = b["damp"] * u(); m.dof_armature[self.dadr] = b["arm"] * u()
        m.dof_frictionloss[self.dadr] = b["fric"] * u(); self.fr0 = b["fr"] * u()[:, None]

    def _only_feet(self):
        m, d = self.model, self.data
        touching = False
        for c in d.contact[:d.ncon]:
            g = c.geom2 if c.geom1 in self.floor else (c.geom1 if c.geom2 in self.floor else None)
            if g is None:
                continue
            touching = True
            if m.geom_bodyid[g] not in self.feet:
                return False
        return touching

    # ------------------------------------------------------------------ reference
    def _build_reference(self, q0):
        keys, durs = [q0], []
        if self.mode == 0:                                   # face-up: roll over first
            keys += [self.q_default + np.asarray(f) for f in self.roll["frames"]]
            durs += list(self.roll["durs"])
        keys += [self._frame_target(f) for f in self.prone["frames"]]
        durs += list(self.prone["durs"])
        self.ref_keys = np.array(keys)
        self.ref_times = np.concatenate([[0.0], np.cumsum(durs)])
        self.T_script = float(self.ref_times[-1])

    def _ref(self, t):
        if t >= self.T_script:
            return self.ref_keys[-1]
        i = min(int(np.searchsorted(self.ref_times, t, side="right")) - 1, len(self.ref_times) - 2)
        x = _minjerk((t - self.ref_times[i]) / (self.ref_times[i + 1] - self.ref_times[i]))
        return self.ref_keys[i] + (self.ref_keys[i + 1] - self.ref_keys[i]) * x

    def _t(self):
        return self.steps * self.control_dt - self.t0           # time since the current attempt started

    def _retry(self):
        """Not standing 1 s after the script ended: start again from where it lies. Face-down (chest axis pointing down)
        -> prone script; face-up or on a side -> roll over first."""
        R = self.data.xmat[self.base].reshape(3, 3)
        prone_ness = -float((R @ np.asarray(self.axis_f, dtype=float))[2])
        self.mode = 1 if prone_ness > 0.5 else 0
        self.t0 = self.steps * self.control_dt
        self._build_reference(self.data.qpos[self.qadr].copy())
        self.tries += 1
        self.max_steps = self.steps + int((self.T_script + self.hold_s) / self.control_dt)

    def _obs(self):
        base = PushRecoveryEnv._obs(self)
        t = self._t()
        extra = np.concatenate([self._ref(t) - self.q_default, [min(1.0, t / self.T_script), float(self.mode == 0)]])
        return np.concatenate([base, extra]).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        self.crouch_start_p = 0.0
        # placeholder reference: the base reset builds an observation before the real one exists
        self.ref_keys = np.array([self.q_default, self.q_default]); self.ref_times = np.array([0.0, 1.0])
        self.T_script = 1.0; self.mode = getattr(self, "mode", 1); self.t0 = 0.0; self.tries = 0
        if hasattr(self, "_srv0"):
            self._randomize_servos()
        super().reset(seed=seed, options=options)            # random face-up / face-down / side sprawl, settled
        self.start_mode = self.MODES[self.mode]
        if self.mode >= 2:                                   # on a side: face-down enough -> prone script, else roll first
            R = self.data.xmat[self.base].reshape(3, 3)
            self.mode = 1 if -float((R @ np.asarray(self.axis_f, dtype=float))[2]) > 0.5 else 0
        self._build_reference(self.data.qpos[self.qadr].copy())
        self.max_steps = int((self.T_script + self.hold_s) / self.control_dt)
        self.a_filt = np.zeros(self.nu); self.prev_action = np.zeros(self.nu); self.prev_action2 = np.zeros(self.nu)
        return self._obs(), {}

    def step(self, action):
        m, d = self.model, self.data
        dt = self.control_dt
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.a_filt = self.action_filter * a + (1.0 - self.action_filter) * self.a_filt
        t = self._t()
        q_ref = self._ref(t + dt)
        desired = q_ref + self.res * self.a_filt
        max_d = self.max_ctrl_speed * dt * 10.0              # effectively off: the script needs fast moves (arm throw)
        self.target = np.clip(desired, self.target - max_d, self.target + max_d)
        self.target = np.clip(self.target, self.ctrl_lo, self.ctrl_hi)
        d.ctrl[:] = self.target
        for _ in range(self.substeps):
            self._servo_limits()
            mujoco.mj_step(m, d)
        self.steps += 1

        R = d.xmat[self.base].reshape(3, 3)
        up_z = float(R[2, 2]); tilt = float(np.arccos(np.clip(up_z, -1, 1)))
        com = d.subtree_com[self.base].copy()
        h = float(com[2] / self.h0)
        q = d.qpos[self.qadr]; qd = d.qvel[self.dadr]; tau = d.actuator_force
        power = float(np.sum(np.abs(tau * qd)))
        after = t >= self.T_script
        standing = False
        r_stand = 0.0
        if after:
            feet = 0.5 * (d.xipos[self.feet[0]] + d.xipos[self.feet[1]])
            off = float(np.linalg.norm((com - feet)[:2]))
            only_feet = self._only_feet()
            standing = bool(only_feet and up_z > 0.9 and h > 0.85)
            r_stand = self.stand_w * float(standing) + np.exp(-(tilt / 0.15) ** 2) + np.exp(-(off / 0.02) ** 2)
        reward = (
            self.pose_w * np.exp(-np.sum((q - q_ref) ** 2) / 0.5 ** 2)
            + self.rise_w * h * max(up_z, 0.0)
            + r_stand
            - self.action_rate_w * np.mean((a - self.prev_action) ** 2)
            - self.action_accel_w * np.mean((a - 2 * self.prev_action + self.prev_action2) ** 2)
            - 0.001 * np.sum(qd ** 2)
            - self.energy_w2 * power
            - 0.01 * np.sum((tau / self.force_limit) ** 2)
            - 2.0 * float(np.max(np.abs(qd)) > 6.0)
        )
        bad = not np.isfinite(d.qpos).all() or np.max(np.abs(qd)) > 60
        if (not bad and after and not standing and self.tries < self.retries and t >= self.T_script + 1.0
                and h < 0.6):
            self._retry()
        if bad:
            reward = -10.0
        self.prev_action2 = self.prev_action
        self.prev_action = a
        truncated = (not bad) and self.steps >= self.max_steps
        info = {"standing": standing, "h": h, "up_z": up_z, "after": after, "mode": self.MODES[self.mode],
                "power": power, "max_qd": float(np.max(np.abs(qd))), "tries": self.tries}
        return self._obs(), float(reward), bool(bad), truncated, info
