"""Squat down from standing and stand back up, on command (Johnny, descriptor2).

Same recipe that made walking work: a smooth scripted REFERENCE motion + a learned RESIDUAL policy on top.

Command: a target squat depth c in [0, 1] (0 = stand, 1 = deepest squat), switched every hold_s seconds between standing
and a random depth. The reference depth d follows c with a minimum-jerk transition of move_s seconds
(d = d0 + (c - d0) * (10x^3 - 15x^4 + 6x^5), x = t / move_s) — smooth start and stop, like a person.

Reference joint offsets (added to the rest pose, both legs):
    knee  = K_max * d
    hip   = -(1 - s) * knee          (hip flexion is negative on Johnny)
    ankle = -s * knee
  so hip + ankle = -knee: the torso stays upright and the soles stay flat (found in the get-up work: a crouch balances when
  hip + ankle ~ -knee). s = how much of the bend is taken at the ankle (shin tilt) vs the hip (torso fold).
    arms: hang at the sides (arm-pitch +-arm_down) and reach forward with depth (arm-roll = -arm_fwd * d) as a counterweight.
  Open-loop (zero residual) this already squats to COM 0.74 h0 and back with < 4 deg tilt (knee command limit is 90 deg).

Observation (64) = base 60 (gravity, gyro, joint pos error, joint vel, previous action; see humanoid_env.py)
                   + [commanded depth c, reference depth d, d's rate * move_s, sign of motion]   ... see _obs()
"""
import numpy as np
import mujoco
from gymnasium import spaces

from humanoid_env import DEFAULT_XML
from walk_env import WalkEnv


def _minjerk(x):
    x = float(np.clip(x, 0.0, 1.0))
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


class SquatEnv(WalkEnv):
    def __init__(self, xml_path=DEFAULT_XML, episode_s=12.0, knee_max=1.45, ankle_share=0.5, arm_down=1.4, arm_fwd=1.0,
                 move_s=1.6, hold_s=(1.5, 3.0), min_depth=0.4, pose_w=3.0, height_w=2.0, energy_w=0.02, **kw):
        kw.setdefault("max_push_bw", 0.0)
        super().__init__(xml_path=xml_path, episode_s=episode_s, ref_arm_down=arm_down, **kw)
        self.knee_max, self.ankle_share, self.arm_fwd = knee_max, ankle_share, arm_fwd
        self.move_s, self.hold_s, self.min_depth = move_s, tuple(hold_s), min_depth
        self.pose_w, self.height_w, self.energy_w = pose_w, height_w, energy_w
        self.depth_cmd, self.depth_ref, self.depth_from, self.move_t = 0.0, 0.0, 0.0, 1e9
        self.fixed_depth = None
        self._leg = np.array(sorted(sum((self._jref[k] for k in ("hip-pitch", "knee", "ankle-pitch")), [])), dtype=int)
        self.observation_space = spaces.Box(-np.inf, np.inf, (60 + 4,), np.float32)

    # ------------------------------------------------------------------ commands / reference
    def set_depth(self, c):
        """Fix the depth command (eval). None = random stand/squat cycling."""
        self.fixed_depth = c
        if c is not None:
            self._new_cmd(float(c))

    def _new_cmd(self, c):
        self.depth_from, self.depth_cmd, self.move_t = self.depth_ref, c, 0.0

    def _sample_command(self):
        # WalkEnv machinery: always 'standing' (no gait clock, no walking reference)
        self.cmd = np.zeros(3); self.standing = True
        rng = self.np_random
        if self.fixed_depth is None:
            c = 0.0 if self.depth_cmd > 0.05 else rng.uniform(self.min_depth, 1.0)   # alternate stand <-> squat
            self._new_cmd(c)
        self.next_cmd_t = self.data.time + self.move_s + rng.uniform(*self.hold_s)

    def _ref_offsets(self):
        q = super()._ref_offsets()               # arms down at the sides, legs at rest (standing)
        k = self.knee_max * self.depth_ref
        for leg in (0, 1):
            q[self._jref["knee"][leg]] += k
            q[self._jref["hip-pitch"][leg]] += -(1.0 - self.ankle_share) * k
            q[self._jref["ankle-pitch"][leg]] += -self.ankle_share * k
        for r in self._jarm["roll"]:
            q[r] += -self.arm_fwd * self.depth_ref
        self._last_ref = q
        return q

    def _obs(self):
        base = super()._obs()          # WalkEnv obs = [grav, gyro, cmd(3), q, qd, prev_a, clock(2), heading]
        grav_gyro, rest = base[:6], base[9:9 + 3 * self.nu]
        moving = float(self.move_t < self.move_s)
        extra = np.array([self.depth_cmd, self.depth_ref, moving * np.sign(self.depth_cmd - self.depth_from),
                          min(1.0, self.move_t / self.move_s)], dtype=np.float32)
        return np.concatenate([grav_gyro, rest, extra]).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        self.depth_cmd = self.depth_ref = self.depth_from = 0.0
        self.move_t = 1e9
        super().reset(seed=seed, options=options)        # calls _sample_command -> first squat command
        if self.fixed_depth is not None:
            self._new_cmd(float(self.fixed_depth))
        self.prev_dref = 0.0
        return self._obs(), {}

    def step(self, action):
        m, d = self.model, self.data
        dt = self.control_dt
        self.move_t += dt
        self.depth_ref = self.depth_from + (self.depth_cmd - self.depth_from) * _minjerk(self.move_t / self.move_s)
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.a_filt = self.action_filter * a + (1.0 - self.action_filter) * self.a_filt
        desired = self.q_default + self._ref_offsets() + self.scale_vec * self.a_filt
        max_d = self.max_ctrl_speed * dt
        self.target = np.clip(desired, self.target - max_d, self.target + max_d)
        self.target = np.clip(self.target, self.ctrl_lo, self.ctrl_hi)
        d.ctrl[:] = self.target
        for _ in range(self.substeps):
            self._apply_push()
            self._servo_limits()
            mujoco.mj_step(m, d)
        self.steps += 1
        if d.time >= self.next_cmd_t:
            self._sample_command()

        R, f, lat = self._heading()
        up_z = float(R[2, 2]); tilt = float(np.arccos(np.clip(up_z, -1.0, 1.0)))
        com = d.subtree_com[self.base].copy()
        v = (com - self.prev_com) / dt; self.prev_com = com
        gyro = d.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()
        q_err = d.qpos[self.qadr] - self.q_default
        q_ref = self._last_ref
        h = [self._geom_bottom(g) for g in self.foot_geoms]
        up = np.array([z > 0.004 for z in h])
        foot_xy = d.xipos[self.feet, :2].copy()
        foot_v = (foot_xy - self.prev_foot_xy) / dt; self.prev_foot_xy = foot_xy
        mid = 0.5 * (foot_xy[0] + foot_xy[1])
        fore_aft = float((com[:2] - mid) @ f[:2])
        tau, qd = d.actuator_force, d.qvel[self.dadr]
        power = float(np.sum(np.abs(tau * qd)))

        # ---- reward (per 0.02 s step) ----
        # pose: leg joints follow the reference squat (sigma ~0.3 rad over 6 joints) - the residual is for balance, not style
        r_pose = np.exp(-np.sum((q_err[self._leg] - q_ref[self._leg]) ** 2) / 0.3 ** 2)
        # depth: knee bend actually reached (mean of both knees) vs reference knee, sigma 0.15 rad - explicit so the policy
        # cannot stay tall by fighting the reference
        kr = self.knee_max * self.depth_ref
        k = float(np.mean(q_err[self._jref["knee"]]))
        r_depth = np.exp(-((k - kr) / 0.15) ** 2)
        reward = (
            self.pose_w * r_pose
            + self.height_w * r_depth
            + 1.0 * np.exp(-(tilt / 0.15) ** 2)               # torso upright (~9 deg scale)
            + 1.0 * np.exp(-(fore_aft / 0.02) ** 2)           # COM over the middle of the feet (2 cm scale)
            + 0.5 * float(not up.any())                       # both soles on the floor
            - 2.0 * float(up.sum())                           # no stepping / heel lifting
            - 5.0 * np.sum(np.sum(foot_v ** 2, axis=1))       # no sliding feet
            - 0.5 * float(np.sum(v[:2] ** 2)) * 100           # no horizontal COM drift (per (0.1 m/s)^2)
            - 0.05 * np.sum(gyro ** 2)                        # no wobble / spinning
            - self.action_rate_w * np.mean((a - self.prev_action) ** 2)
            - self.action_accel_w * np.mean((a - 2 * self.prev_action + self.prev_action2) ** 2)
            - 0.001 * np.sum(qd ** 2)                         # joint speed
            - self.energy_w * power                           # mechanical power, W
            - self.arm_pose_w * np.sum((q_err - q_ref)[self.arm_idx] ** 2)
            - 0.01 * np.sum((tau / self.force_limit) ** 2)
            - self.arm_contact_w * self._arm_touch()           # arms must not touch torso/legs (self_collision="arms")
        )
        fell = bool(up_z < 0.6 or com[2] < 0.45 * self.h0 or not np.isfinite(d.qpos).all())
        if fell:
            reward -= 10.0
        self.prev_action2 = self.prev_action
        self.prev_action = a
        truncated = (not fell) and self.steps >= self.max_steps
        info = {"fell": fell, "tilt": tilt, "com_h": float(com[2] / self.h0), "depth_ref": self.depth_ref,
                "depth_cmd": self.depth_cmd, "knee": k, "knee_ref": kr, "foot_up": int(up.sum()), "power": power,
                "fore_aft": fore_aft}
        return self._obs(), float(reward), fell, truncated, info
