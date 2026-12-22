"""Get-up environment: start lying on the floor (back / front / either side, random yaw and
random joint configuration) and learn to stand up and stay standing.

Reward is shaped for a SMOOTH, ENERGY-EFFICIENT, human-like get-up:
  * penalties on mechanical power, torque, joint speed/acceleration, vertical rise speed,
  * optional stage bonuses (kneeling, hands+knees, a strict feet-only squat) and a dense 'feet under the
    body' term that leads from kneeling to a half-kneel/squat (see step()),
  * optional crouched starts (training only) so crouch -> stand is learned before it is ever reached from the floor,
  * once standing: tight rewards/penalties on torso lean, leg deviation, COM over feet, and
    4x stronger anti-jitter penalties.

Self-collision is ON by default here: without it the limbs could pass through the torso and
the policy would learn get-up motions that are physically impossible.

Sanity check:  python getup_env.py descriptor2.xml
"""
import sys

import mujoco
import numpy as np

from humanoid_env import DEFAULT_XML, PushRecoveryEnv


def _quat(axis, angle):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, dtype=np.float64), float(angle))
    return q


def _mul(a, b):
    r = np.zeros(4)
    mujoco.mju_mulQuat(r, a, b)
    return r


class GetUpEnv(PushRecoveryEnv):
    MODES = ("supine", "prone", "left side", "right side")

    def __init__(self, xml_path=DEFAULT_XML, episode_s=12.0, action_scale=1.0,
                 self_collision=True, free_arms=True, mode_probs=(0.35, 0.35, 0.15, 0.15),
                 kneel_bonus=1.5, hand_bonus=1.0, squat_bonus=2.0, energy_w=0.01, max_rise_speed=0.3, lean_scale=0.12,
                 arm_rest_w=0.3, pen_cap=15.0, pen_scale=1.0, feet_under_w=0.0, crouch_start_p=0.0, **kw):
        # servo dynamics (joint_damping, armature, frictionloss, knee_min) are handled by PushRecoveryEnv via **kw
        kw.pop("max_push_bw", None)
        kw.pop("forward", None)
        kw.setdefault("arm_action_scale", 1.5)
        kw.setdefault("action_rate_w", 1.0)
        kw.setdefault("action_accel_w", 1.0)
        super().__init__(xml_path=xml_path, episode_s=episode_s, action_scale=action_scale,
                         self_collision=self_collision, free_arms=free_arms, max_push_bw=0.0, **kw)
        m = self.model
        jid = m.actuator_trnid[:, 0]
        lim = m.jnt_limited[jid].astype(bool)
        self.q_lo = np.maximum(np.where(lim, m.jnt_range[jid, 0], self.ctrl_lo), self.ctrl_lo)
        self.q_hi = np.minimum(np.where(lim, m.jnt_range[jid, 1], self.ctrl_hi), self.ctrl_hi)
        self.mode_probs = np.asarray(mode_probs, dtype=float) / np.sum(mode_probs)
        self.kneel_bonus, self.energy_w, self.max_rise_speed = kneel_bonus, energy_w, max_rise_speed
        self.lean_scale, self.arm_rest_w = lean_scale, arm_rest_w
        self.hand_bonus = hand_bonus
        self.squat_bonus = squat_bonus
        self.feet_under_w = feet_under_w        # dense shaping: soles down and feet under the COM (see step())
        self.crouch_start_p = crouch_start_p    # training-only: fraction of episodes that start crouched on the feet
        # 'flat foot' test: direction of world-up in each foot's own frame, measured in the nominal standing pose
        zhat = np.array([0.0, 0.0, 1.0])
        self.foot_up_local = [self.data.xmat[b].reshape(3, 3).T @ zhat for b in self.feet]
        self.pen_cap = pen_cap                 # total penalty per step is capped so no single term can swamp the reward
        self.pen_scale = float(pen_scale)       # penalty curriculum: small early so exploring the get-up is cheap
        self.last_terms = {}
        self.arm_geoms = []                    # forearm / elbow geoms: Johnny may rest on these while the legs move
        for b in range(m.nbody):
            nm = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
            if "elbow" in nm or "eblow" in nm:
                self.arm_geoms += list(range(int(m.body_geomadr[b]), int(m.body_geomadr[b]) + int(m.body_geomnum[b])))
        self.knee_geoms = []
        for b in range(m.nbody):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if "knee" in name.lower():
                self.knee_geoms += list(range(int(m.body_geomadr[b]), int(m.body_geomadr[b]) + int(m.body_geomnum[b])))
        self.stand_steps = 0
        self.t_first_stand = None
        self.mode = 0

    def set_pen_scale(self, s):
        self.pen_scale = float(s)

    def _floor_touch(self):
        d, touch = self.data, set()
        for k in range(d.ncon):
            g1, g2 = int(d.contact[k].geom1), int(d.contact[k].geom2)
            if g1 == self.floor:
                touch.add(g2)
            elif g2 == self.floor:
                touch.add(g1)
        return touch

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        m, d, rng = self.model, self.data, self.np_random

        if rng.uniform() < self.crouch_start_p:
            return self._reset_crouched()
        q = np.clip(self.q_default + rng.uniform(-0.5, 0.5, self.nu), self.q_lo, self.q_hi)
        self.mode = int(rng.choice(4, p=self.mode_probs))
        tilt = rng.uniform(-0.2, 0.2)
        if self.mode == 0:      # supine: rotate -90 deg about the robot's left axis
            q_lie = _quat(self.axis_l, -np.pi / 2 + tilt)
        elif self.mode == 1:    # prone
            q_lie = _quat(self.axis_l, np.pi / 2 + tilt)
        elif self.mode == 2:    # on its left/right side: rotate about the forward axis
            q_lie = _quat(self.axis_f, np.pi / 2 + tilt)
        else:
            q_lie = _quat(self.axis_f, -np.pi / 2 + tilt)
        quat = _mul(_quat([0, 0, 1], rng.uniform(-np.pi, np.pi)), q_lie)

        # rotate about the robot's COM (the base frame sits at the CAD origin, not at the COM)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, quat)
        R = R.reshape(3, 3)
        d.qpos[0:3] = np.array([self.com0[0], self.com0[1], 0.0]) - R @ self.com0
        d.qpos[3:7] = quat
        d.qpos[self.qadr] = q
        mujoco.mj_forward(m, d)
        lowest = np.min((d.geom_xpos[:, 2] - m.geom_rbound)[self.robot_geoms])
        d.qpos[2] += 0.01 - lowest                       # start just above the floor, then let it drop

        return self._settle(q)

    def _reset_crouched(self):
        """Start upright on flat feet in a random squat / crouch (training-only start-state curriculum).

        Why: from lying, the squat and standing states are reached so rarely that their rewards never get
        learned (getup_v3/v3c sat in a kneel at 0% squat). Starting some episodes partway up teaches
        crouch -> stand first, so the value function knows the squat is worth reaching from below.
        Crouch geometry (found by a static sweep on descriptor2): the torso stays upright and the COM over the
        feet when hip + ankle ~= -knee (on Johnny hip FLEXION is negative). Knee K is sampled, and -K is split
        between ankle and hip; stable crouches span COM ~0.76-0.94 of standing height.
        """
        m, d, rng = self.model, self.data, self.np_random
        self.mode = len(self.MODES)                      # "crouch"
        q = self.q_default + rng.uniform(-0.05, 0.05, self.nu)
        q[self.arm_idx] = self.q_default[self.arm_idx] + rng.uniform(-0.5, 0.5, len(self.arm_idx))
        K, s = rng.uniform(0.2, 1.4), rng.uniform(0.15, 0.85)
        for side in ("left", "right"):
            q[self.joint_names.index(f"{side}-knee")] = K
            q[self.joint_names.index(f"{side}-ankle-pitch")] = -s * K + rng.uniform(-0.08, 0.08)
            q[self.joint_names.index(f"{side}-hip-pitch")] = -(1 - s) * K + rng.uniform(-0.08, 0.08)
        q = np.clip(q, self.q_lo, self.q_hi)
        mujoco.mj_resetData(m, d)
        d.qpos[3:7] = _quat([0, 0, 1], rng.uniform(-np.pi, np.pi))
        d.qpos[self.qadr] = q
        mujoco.mj_forward(m, d)
        d.qpos[2] -= self._lowest_vertex() - 0.002      # exact mesh bottom, so it drops only 2 mm onto the feet
        return self._settle(q)

    def _lowest_vertex(self):
        return min(self._geom_bottom(g) for g in self.robot_geoms)

    def _settle(self, q):
        m, d = self.model, self.data
        self.target = q.copy()
        d.ctrl[:] = self.target
        self.a_filt = np.clip((q - self.q_default) / self.scale_vec, -1.0, 1.0)
        self.prev_action = self.a_filt.copy()
        self.prev_action2 = self.a_filt.copy()
        for _ in range(80):                              # 0.4 s: settle onto the floor
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        d.time = 0.0
        self.steps = 0
        self.stand_steps = 0
        self.t_first_stand = None
        self.prev_com = d.subtree_com[self.base].copy()
        return self._obs(), {}

    # ------------------------------------------------------------------ step
    def step(self, action):
        m, d = self.model, self.data
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.a_filt = self.action_filter * a + (1.0 - self.action_filter) * self.a_filt
        desired = self.q_default + self.scale_vec * self.a_filt
        max_d = self.max_ctrl_speed * self.control_dt
        self.target = np.clip(np.clip(desired, self.target - max_d, self.target + max_d), self.ctrl_lo, self.ctrl_hi)
        d.ctrl[:] = self.target
        for _ in range(self.substeps):
            self._servo_limits()
            mujoco.mj_step(m, d)
        self.steps += 1

        R = d.xmat[self.base].reshape(3, 3)
        up_z = float(R[2, 2])
        tilt = float(np.arccos(np.clip(up_z, -1.0, 1.0)))
        com = d.subtree_com[self.base].copy()
        com_off = com[:2] - self._feet_mid()[:2] - self.com_off0
        vz = float((com[2] - self.prev_com[2]) / self.control_dt)
        self.prev_com = com
        q_err = d.qpos[self.qadr] - self.q_default
        qd = d.qvel[self.dadr]
        tau = d.actuator_force.copy()
        gyro = d.sensordata[self.gyro_adr:self.gyro_adr + 3]
        touch = self._floor_touch()
        contact = np.array([g in touch for g in self.foot_geoms])
        knee_contact = any(g in touch for g in self.knee_geoms)
        hand_contact = any(g in touch for g in self.arm_geoms)

        # a foot counts as DOWN if its lowest point is within 4 mm of the floor, not only on exact contact:
        # with any action noise Johnny hops by fractions of a mm, both feet lose contact on ~20-70% of steps,
        # and a contact-based check made the stand reward flicker off while it was standing perfectly upright
        feet_down = any(self._geom_bottom(g) < 0.004 for g in self.foot_geoms)
        standing = bool(up_z > 0.9 and com[2] > 0.8 * self.h0 and feet_down)
        self.stand_steps = self.stand_steps + 1 if standing else 0
        if standing and self.t_first_stand is None:
            self.t_first_stand = self.steps * self.control_dt
        kneeling = bool((not standing) and knee_contact and up_z > 0.8 and 0.3 * self.h0 < com[2] < 0.85 * self.h0)
        # squat stage (STRICT - an earlier looser version was exploited by sitting/crumpling on the floor):
        #   * the ONLY things touching the floor are the two feet (no hips, shins, knees, torso, hands),
        #   * both feet are FLAT (foot "up" within ~25 deg of vertical),
        #   * torso upright, COM clearly above the floor (>= 40% of standing height) and over the feet.
        # It is the rung between kneeling and standing and pays more than kneeling.
        only_feet = touch <= set(self.foot_geoms)
        feet_flat = all(float((d.xmat[b].reshape(3, 3) @ up)[2]) > 0.9 for b, up in zip(self.feet, self.foot_up_local))
        squat = bool((not standing) and contact.all() and only_feet and feet_flat and up_z > 0.85
                     and 0.4 * self.h0 < com[2] < 0.85 * self.h0 and np.linalg.norm(com_off) < 0.06)
        # feet-under shaping (dense, up to feet_under_w per step): getup_v3c knelt with its soles facing UP and the
        # feet ~10 cm from under the COM, and the 0/1 squat bonus never fired, so nothing pointed toward it.
        # Each foot earns 0.5 * soles-down score * fore-aft closeness of the foot to the COM (along the robot's
        # heading; lateral is ignored because the feet sit +-6 cm to the side of the COM even when standing). One foot
        # placed = a half-kneel (the human way up, needed anyway with a 90 deg knee limit); both = squat.
        # Only paid while the torso is fairly upright and the COM is off the floor, so lying or sitting with
        # the feet tucked in earns nothing; not paid when standing (the stand terms take over).
        feet_under = 0.0
        if self.feet_under_w > 0 and (not standing) and up_z > 0.7 and com[2] > 0.35 * self.h0:
            fwd = (R @ self.axis_f)[:2]
            fwd = fwd / (np.linalg.norm(fwd) + 1e-9)
            for b, up in zip(self.feet, self.foot_up_local):
                down = float(np.clip((d.xmat[b].reshape(3, 3) @ up)[2], 0.0, 1.0))
                dist = abs(float((d.xipos[b][:2] - com[:2]) @ fwd))
                feet_under += 0.5 * self.feet_under_w * down * np.exp(-(dist / 0.06) ** 2)
        # hand-assisted stage (hands/forearms + knees on the floor, torso lifted but not yet upright)
        assist = bool((not standing) and knee_contact and hand_contact and up_z < 0.8 and com[2] > 0.4 * self.h0)

        leg_dev = float(np.sum((q_err * self.pose_mask) ** 2))
        da = a - self.prev_action
        accel = a - 2 * self.prev_action + self.prev_action2
        power = float(np.sum(np.abs(tau * qd)))                  # mechanical power, W

        pos = {"upright": ((up_z + 1.0) / 2.0) ** 2,
               "height": 2.0 * float(np.clip(com[2] / self.h0, 0.0, 1.0)),
               "kneel": self.kneel_bonus * float(kneeling),          # stable intermediate: knees down, torso up
               "hands": self.hand_bonus * float(assist),
               "squat": self.squat_bonus * float(squat),             # stepping stone: crouched on flat feet only
               "feet_under": feet_under}
        pen = {}
        if standing:
            pos["stand"] = (1.0 + 2.0 * np.exp(-leg_dev / 0.15)
                            + 2.0 * np.exp(-(tilt / self.lean_scale) ** 2)
                            + 1.0 * np.exp(-(np.linalg.norm(com_off) / 0.03) ** 2))
            pen["lean_legs_arms"] = (3.0 * tilt ** 2 + 1.0 * np.sqrt(leg_dev)
                                     + self.arm_rest_w * np.sum(q_err[self.arm_idx] ** 2))
        jit = 4.0 if standing else 1.0                               # much stricter about jitter once standing
        pen["action"] = jit * (self.action_rate_w * np.mean(da ** 2) + self.action_accel_w * np.mean(accel ** 2))
        pen["qvel"] = (0.02 if standing else 0.0005) * np.sum(qd ** 2)
        pen["energy"] = self.energy_w * power
        pen["torque"] = 0.01 * np.sum((tau / self.force_limit) ** 2)
        pen["speed"] = 0.05 * np.sum(np.maximum(np.abs(qd) - 2.5, 0.0) ** 2)   # no violent joint speeds
        pen["rise"] = 10.0 * max(0.0, vz - self.max_rise_speed) ** 2          # no explosive rising
        pen["gyro"] = 0.02 * np.sum(gyro ** 2)
        pen["arm"] = self.arm_pose_w * np.sum(q_err[self.arm_idx] ** 2)
        reward = sum(pos.values()) - min(self.pen_scale * sum(pen.values()), self.pen_cap)
        self.last_terms = {**pos, **{"-" + k: float(v) for k, v in pen.items()}}
        qacc_rms = float(np.sqrt(np.mean(d.qacc[self.dadr] ** 2)))
        self.prev_action2 = self.prev_action
        self.prev_action = a
        # physics blow-up (NaN or absurd joint speed): end the episode with a fixed small penalty instead of
        # letting one glitch dominate the return
        bad = bool((not np.isfinite(d.qpos).all()) or float(np.max(np.abs(qd))) > 60.0)
        if bad:
            reward = -10.0
        truncated = (not bad) and self.steps >= self.max_steps
        info = {"fell": bad, "standing": standing, "held_s": self.stand_steps * self.control_dt,
                "t_first_stand": self.t_first_stand, "mode": (self.MODES + ("crouch",))[self.mode],
                "kneeling": kneeling, "assist": assist, "squat": squat, "hand": hand_contact, "power": power, "max_qd": float(np.max(np.abs(qd))),
                "da_abs": float(np.mean(np.abs(da))), "qacc_rms": qacc_rms, "tilt": tilt, "leg_dev": float(np.sqrt(leg_dev))}
        return self._obs(), float(reward), bad, truncated, info


def sanity_check(xml):
    env = GetUpEnv(xml, obs_noise=False)
    print(f"obs dim={env.observation_space.shape[0]}  forward axis={env.axis_f[:2]}  self_collision=on  "
          f"knee geoms={len(env.knee_geoms)} arm/forearm geoms={len(env.arm_geoms)}")
    for seed in range(4):
        obs, _ = env.reset(seed=seed)
        assert obs.shape == env.observation_space.shape
        d = env.data
        R = d.xmat[env.base].reshape(3, 3)
        print(f"  start {env.MODES[env.mode]:<11} up_z={R[2, 2]:+.2f}  COM height={d.subtree_com[env.base][2]:.3f} m "
              f"(standing = {env.h0:.3f})")
        rs = [env.step(np.zeros(env.nu))[1] for _ in range(25)]
        print(f"      per-step reward over 25 zero-action steps: min {min(rs):.2f}  max {max(rs):.2f}  (must stay within about -10..20)")


if __name__ == "__main__":
    sanity_check(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_XML)