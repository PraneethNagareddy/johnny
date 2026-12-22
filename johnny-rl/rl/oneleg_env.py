"""Stand and balance on one leg, on command (Johnny, descriptor2). Reference motion + learned residual (as walk/squat).

Command: stance side c in {-1 = right, 0 = both feet, +1 = left}, alternating both -> one leg -> both -> other leg,
each held hold_s seconds. A progress variable p follows the command: 0 = both feet, 1 = weight shifted, 2 = foot lifted.
p moves at 1/shift_s per second below 1 and 1/lift_s above (shift first, then lift; lower first, then shift back), and
each segment is shaped with minimum jerk, so the motion starts and stops smoothly.

Reference joint offsets (s = shift amount, l = lift amount, both 0..1; side sign g = +1 for LEFT stance, -1 for right):
  both legs:  ankle roll  = -g * lean * s       (MJCF "ankle-roll", forward axis: tilts the legs, body moves over the stance foot)
              true hip roll = +g * lean * s     (MJCF "hip-yaw" turns about the FORWARD axis: keeps the torso level)
  free leg:   knee = lift_knee * l,  hip pitch = -knee/2,  ankle pitch = -knee/2   (foot stays level)
  arms: hang at the sides.
Open-loop (zero residual) lean 0.3 / knee 1.0 holds the left foot alone for 4 s with the right foot >= 2.6 cm up.

Observation (64) = base 60 (gravity, gyro, joint pos err, joint vel, previous action) + [commanded side, active side, s, l].

Reward per 0.02 s step (all terms explained):
  + pose_w * exp(-sum_legs (q - q_ref)^2 / 0.3^2)        follow the reference (residual is for balance)
  + bal_w  * exp(-(|COM_xy - target_xy| / 1.5 cm)^2)     target = feet midpoint moved toward the stance foot by s
  + 1.5 * l * clip(free-foot clearance / 2 cm, 0, 1)      actually lift the free foot
  - 2 * [stance foot lifted]  - 2 * l * [free foot on the floor after the lift]   (when l > 0.5)
  + 1.0 * exp(-(tilt / 0.1)^2)                            torso upright
  - 5 * sum planted-foot speed^2  - 0.05 * |gyro|^2       no sliding, no wobble
  - action rate / acceleration - 0.001 * sum qdot^2 - energy_w * sum|tau * qdot| - 0.01 * sum (tau/limit)^2
  + arm_w * exp(-sum_arms (q - q_ref)^2 / 0.5^2)  - arm_contact_w * (# arm<->body contacts, max 3)   (v3: 1.0 / 1.0)
  - free_contact_w * (# contacts of the lifted leg with the other leg or floor, max 3)   (v4: lifted leg must be truly in the air)
  - 10 on a fall (up_z < 0.6 or COM < 0.6 h0)
"""
import numpy as np
import mujoco
from gymnasium import spaces

from humanoid_env import DEFAULT_XML
from walk_env import WalkEnv


def _minjerk(x):
    x = float(np.clip(x, 0.0, 1.0))
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


class OneLegEnv(WalkEnv):
    def __init__(self, xml_path=DEFAULT_XML, episode_s=16.0, lean=0.3, lift_knee=1.0, shift_s=1.2, lift_s=0.8,
                 hold_s=(2.0, 4.0), pose_w=2.0, bal_w=2.0, energy_w=0.02, arm_w=0.0, arm_contact_w=0.0, free_abd=None, free_contact_w=0.0, **kw):
        kw.setdefault("max_push_bw", 0.0)
        super().__init__(xml_path=xml_path, episode_s=episode_s, ref_arm_down=1.4, **kw)
        self.lean, self.lift_knee, self.shift_s, self.lift_s = lean, lift_knee, shift_s, lift_s
        self.hold_s, self.pose_w, self.bal_w, self.energy_w = tuple(hold_s), pose_w, bal_w, energy_w
        J = self.joint_names.index
        self._ar = [J("left-ankle-roll"), J("right-ankle-roll")]
        self._hr = [J("left-hip-yaw"), J("right-hip-yaw")]              # MJCF "hip-yaw" = true hip roll
        self._legs = np.array([i for i, n in enumerate(self.joint_names) if "arm" not in n], dtype=int)
        # arms (oneleg_v2 pressed the elbows into the torso/battery to brace): reward hanging at the sides, penalise
        # any arm<->body contact (only meaningful with self_collision=True)
        self.arm_w, self.arm_contact_w = arm_w, arm_contact_w
        m = self.model
        self._arm_bodies = {b for b in range(m.nbody) if any(k in m.body(b).name for k in ("shoulder", "elbow", "eblow"))}
        self._floor_geoms = {g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE}
        # free leg: oneleg_v1-v3 lifted it with the same hip-roll lean as the stance leg, which tilts it inward under the body
        # and the lifted foot RESTED on the stance ankle (100 % of lifted steps). free_abd: as it lifts, the free leg undoes
        # the lean (hangs straight from the level pelvis) and swings free_abd rad OUTWARD (None = old v1-v3 reference); free_contact_w penalises any
        # contact of the free leg with the other leg or anything (it must be truly in the air).
        self.free_abd, self.free_contact_w = free_abd, free_contact_w
        self._leg_side = {}
        for b in range(m.nbody):
            nm = m.body(b).name
            if any(k in nm for k in ("hip", "knee", "ankle", "foot")):
                self._leg_side[b] = 0 if nm.startswith("left") else (1 if nm.startswith("right") else None)
        self.fixed_side = None
        self.cmd_side, self.side, self.p = 0, 0, 0.0
        self.observation_space = spaces.Box(-np.inf, np.inf, (60 + 4,), np.float32)

    # ------------------------------------------------------------------ commands / reference
    def set_side(self, c):
        """Fix the command for eval: +1 left leg, -1 right leg, 0 both feet, None = random alternation."""
        self.fixed_side = c
        if c is not None:
            self.cmd_side = int(c)

    def _sample_command(self):
        self.cmd = np.zeros(3); self.standing = True                  # WalkEnv machinery: no gait clock
        rng = self.np_random
        if self.fixed_side is None:
            if self.cmd_side != 0:
                self.cmd_side = 0
            else:
                self.cmd_side = int(rng.choice([-1, 1]))
        self.next_cmd_t = self.data.time + rng.uniform(*self.hold_s) + (self.shift_s + self.lift_s if self.cmd_side else 0.0)

    def _advance(self, dt):
        """Move p toward 2 (one leg) or 0 (both feet). Sides change only with both feet down (p = 0)."""
        if self.p == 0.0 and self.cmd_side != 0:
            self.side = self.cmd_side
        target = 2.0 if (self.cmd_side != 0 and self.side == self.cmd_side) else 0.0
        if target > self.p:
            self.p = min(1.0, self.p + dt / self.shift_s) if self.p < 1.0 else min(2.0, self.p + dt / self.lift_s)
        elif target < self.p:
            self.p = max(1.0, self.p - dt / self.lift_s) if self.p > 1.0 else max(0.0, self.p - dt / self.shift_s)

    def _sl(self):
        return _minjerk(min(self.p, 1.0)), _minjerk(max(self.p - 1.0, 0.0))

    def _ref_offsets(self):
        q = super()._ref_offsets()                                     # arms down, legs at rest
        s, l = self._sl()
        g = float(self.side)
        if g == 0:
            self._last_ref = q
            return q
        for j in self._ar:
            q[j] += -g * self.lean * s
        for j in self._hr:
            q[j] += g * self.lean * s
        free = 1 if g > 0 else 0                                       # left stance -> right leg is free
        if self.free_abd is not None:
            # blend the free leg from the shared lean (both feet down) to straight + abducted outward (lifted).
            # Sign found by sweep: -g on the MJCF hip-yaw (true hip roll) of the free leg moves it AWAY from the stance leg.
            q[self._hr[free]] += -g * self.lean * s * l - g * (-self.free_abd) * l
            q[self._ar[free]] += g * self.lean * s * l + g * (-self.free_abd) * l
        k = self.lift_knee * l
        q[self._jref["knee"][free]] += k
        q[self._jref["hip-pitch"][free]] += -k / 2
        q[self._jref["ankle-pitch"][free]] += -k / 2
        self._last_ref = q
        return q

    def _obs(self):
        base = super()._obs()
        s, l = self._sl()
        extra = np.array([self.cmd_side, self.side, s, l], dtype=np.float32)
        return np.concatenate([base[:6], base[9:9 + 3 * self.nu], extra]).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        self.cmd_side, self.side, self.p = 0, 0, 0.0
        super().reset(seed=seed, options=options)
        if self.fixed_side is not None:
            self.cmd_side = int(self.fixed_side)
        self.prev_foot_xy = self.data.xipos[self.feet, :2].copy()
        return self._obs(), {}

    def step(self, action):
        m, d = self.model, self.data
        dt = self.control_dt
        self._advance(dt)
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.a_filt = self.action_filter * a + (1.0 - self.action_filter) * self.a_filt
        desired = self.q_default + self._ref_offsets() + self.scale_vec * self.a_filt
        max_d = self.max_ctrl_speed * dt
        self.target = np.clip(np.clip(desired, self.target - max_d, self.target + max_d), self.ctrl_lo, self.ctrl_hi)
        d.ctrl[:] = self.target
        for _ in range(self.substeps):
            self._apply_push(); self._servo_limits(); mujoco.mj_step(m, d)
        self.steps += 1
        if d.time >= self.next_cmd_t:
            self._sample_command()

        R = d.xmat[self.base].reshape(3, 3)
        up_z = float(R[2, 2]); tilt = float(np.arccos(np.clip(up_z, -1, 1)))
        com = d.subtree_com[self.base].copy()
        gyro = d.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()
        q_err = d.qpos[self.qadr] - self.q_default; q_ref = self._last_ref
        qd, tau = d.qvel[self.dadr], d.actuator_force
        foot_xy = d.xipos[self.feet, :2].copy()
        foot_v = (foot_xy - self.prev_foot_xy) / dt; self.prev_foot_xy = foot_xy
        h = np.array([self._geom_bottom(g) for g in self.foot_geoms])
        down = h < 0.004
        s, l = self._sl()
        mid = foot_xy.mean(axis=0)
        if self.side != 0:
            st = 0 if self.side > 0 else 1; fr = 1 - st
            target = mid + s * (foot_xy[st] - mid)
            r_lift = 1.5 * l * float(np.clip(h[fr] / 0.02, 0.0, 1.0))
            pen_feet = 2.0 * float(not down[st]) + (2.0 * float(down[fr]) if l > 0.5 else 0.0)
            slip = np.sum(foot_v[st] ** 2) * float(down[st])
        else:
            target = mid
            r_lift = 0.0
            pen_feet = 2.0 * float((~down).sum())
            slip = float(np.sum(np.sum(foot_v ** 2, axis=1) * down))
        bal_err = float(np.linalg.norm(com[:2] - target))
        power = float(np.sum(np.abs(tau * qd)))
        free_touch = 0                                       # contacts of the free leg (with anything) while lifted
        if self.side != 0 and l > 0.5:
            fr_leg = 1 if self.side > 0 else 0
            for c in d.contact[:d.ncon]:
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                # free leg vs the OTHER leg or the floor (torso<->hip-bracket hull overlap is a mesh artifact, ignored)
                s1, s2 = self._leg_side.get(b1), self._leg_side.get(b2)
                fl = c.geom1 in self._floor_geoms or c.geom2 in self._floor_geoms
                if (s1 == fr_leg and (s2 == 1 - fr_leg or fl)) or (s2 == fr_leg and (s1 == 1 - fr_leg or fl)):
                    free_touch += 1
        arm_touch = 0
        if self.arm_contact_w > 0:
            for c in d.contact[:d.ncon]:
                if c.geom1 in self._floor_geoms or c.geom2 in self._floor_geoms:
                    continue
                if (m.geom_bodyid[c.geom1] in self._arm_bodies) != (m.geom_bodyid[c.geom2] in self._arm_bodies):
                    arm_touch += 1
        r_arm = np.exp(-np.sum((q_err - q_ref)[self.arm_idx] ** 2) / 0.5 ** 2)
        reward = (
            self.arm_w * r_arm                                  # arms hang at the sides (sigma 0.5 rad over 6 arm joints)
            - self.arm_contact_w * min(arm_touch, 3)            # arms must not touch / lean on the body
            - self.free_contact_w * min(free_touch, 3)          # lifted leg truly in the air (no resting on the other leg)
            + self.pose_w * np.exp(-np.sum((q_err[self._legs] - q_ref[self._legs]) ** 2) / 0.3 ** 2)
            + self.bal_w * np.exp(-(bal_err / 0.015) ** 2)
            + r_lift - pen_feet
            + 1.0 * np.exp(-(tilt / 0.1) ** 2)
            - 5.0 * slip - 0.05 * np.sum(gyro ** 2)
            - self.action_rate_w * np.mean((a - self.prev_action) ** 2)
            - self.action_accel_w * np.mean((a - 2 * self.prev_action + self.prev_action2) ** 2)
            - 0.001 * np.sum(qd ** 2) - self.energy_w * power
            - self.arm_pose_w * np.sum((q_err - q_ref)[self.arm_idx] ** 2)
            - 0.01 * np.sum((tau / self.force_limit) ** 2)
        )
        fell = bool(up_z < 0.6 or com[2] < 0.6 * self.h0 or not np.isfinite(d.qpos).all())
        if fell:
            reward -= 10.0
        self.prev_action2 = self.prev_action
        self.prev_action = a
        truncated = (not fell) and self.steps >= self.max_steps
        info = {"fell": fell, "tilt": tilt, "side": self.side, "cmd_side": self.cmd_side, "s": s, "l": l,
                "arm_touch": arm_touch, "free_touch": free_touch, "clear_l": float(h[0]), "clear_r": float(h[1]), "bal_err": bal_err, "power": power}
        return self._obs(), float(reward), fell, truncated, info
