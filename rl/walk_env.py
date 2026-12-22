"""Velocity-command walking environment for the 18-DOF humanoid.

Subclasses PushRecoveryEnv (same MJCF handling, collision filtering, action
mapping, push machinery) and adds:
  * a command (forward vx, lateral vy, yaw rate) given in the robot's heading frame
  * a gait clock (sin/cos of phase) and a contact-schedule reward that shapes alternating steps
  * foot-clearance, foot-slip and velocity-tracking rewards
  * straight-line rewards: heading hold + cross-track error against a virtual reference walker
    that follows the command; heading error is also fed to the policy (heading_in_obs)

Sanity check:  python walk_env.py descriptor2.xml
"""
import sys

import mujoco
import numpy as np
from gymnasium import spaces

from humanoid_env import DEFAULT_XML, PushRecoveryEnv

def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


AXES = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0)}


class WalkEnv(PushRecoveryEnv):
    def __init__(
        self,
        xml_path=DEFAULT_XML,
        forward=None,              # None = auto-detect from foot positions, or one of "+x","-x","+y","-y"
        episode_s=20.0,
        gait_period=0.7,           # seconds per full gait cycle (left+right step)
        stance_frac=0.6,           # fraction of the cycle each foot is on the ground
        swing_height=0.02,         # target foot clearance (m)
        vx_range=(-0.05, 0.25),    # m/s, forward
        vy_range=(-0.08, 0.08),    # m/s, lateral (left positive)
        yaw_range=(-0.5, 0.5),     # rad/s (counter-clockwise positive)
        stand_prob=0.15,           # fraction of commands that are "stand still"
        cmd_interval=(2.0, 4.0),
        cmd_scale=1.0,             # curriculum multiplier on the command ranges
        max_push_bw=0.1,
        heading_in_obs=True,       # feed heading error (yaw - reference yaw) to the policy
        stride_w=0.0,              # touchdown bonus for a real forward step (0 = off, old reward); see step()
        min_stride=0.05,           # m, smallest stride target (same-foot liftoff -> touchdown, forward)
        min_air=0.15,              # s, a step only counts if the foot was off the floor at least this long
        contact_w=1.0,             # weight of the gait-clock contact-schedule reward
        foot_down_h=None,          # m: foot counts as down if its lowest point is below this (None = exact contact)
        slip_w=0.0,                # linear penalty per m/s of horizontal speed of any foot within near_h of the floor
        near_h=0.005,              # m
        swing_w=1.5,               # weight of the swing-foot clearance reward
        sway_w=0.0,                # weight-shift reward: COM sways over the foot the gait clock says is planted
        sway_amp=0.03,             # m, lateral COM sway amplitude
        foot_track_w=0.0,          # dense swing-foot height tracking along the gait clock
        vel_sigma=0.15,            # m/s, width of the velocity-tracking reward
        ref_roll=0.0,              # rad: reference gait - hip/ankle roll sway that puts the weight on the stance foot
        ref_lift=0.0,              # rad: reference gait - knee bend at mid-swing (hip/ankle follow to keep the foot level)
        ref_stride=0.0,            # gain on the reference fore-aft thigh swing (1 = stride matches commanded speed)
        ref_sway_lead=0.05,        # phase lead of the sway relative to the stance window
        ref_arm_down=0.0,          # rad: lower the arms from the T-pose rest to the sides (left pitch +, right pitch -)
        ref_arm_swing=0.0,         # gain: arm fore-aft swing = gain x opposite thigh angle (human counter-swing)
        joint_energy_w=0.0,        # penalty per watt of |tau*qd| on the arm and hip-yaw joints (anti-fidget)
        energy_skip_arm_roll=False,  # leave arm-roll (the swing joint) out of that penalty
        ref_turn=0.0,              # gain: reference foot-yaw sweep on the vertical-axis hip joint (1 = matches yaw command)
        flight_w=2.0,              # penalty per step with both feet off the floor (lower it for running)
        cmd_mix=None,              # dict of command-mode probabilities, e.g. {"fwd":.3,"back":.2,"spin":.2,"arc":.2,"stand":.1}
        inplace_step_w=0.5,        # stride bonus (fraction of stride_w) per clean step when the command has no forward speed
        arm_track_w=0.0,           # reward for following the reference arm counter-swing (arm-roll), sigma 0.15 rad per arm
        arm_track_sigma=0.15,      # rad, width of that kernel (0.15 gave no gradient for omni_v2's ~0.6 rad arms-out error)
        arm_track_stand=False,     # apply the arm tracking while standing still too (omni_v3 kept arms 42 deg out at rest)
        arm_track_pitch=False,     # also track arm-pitch (arms down at the sides): omni_v1 lifted them ~45 deg while spinning
        stance_w=0.0,              # reward for a natural stance width WHILE STANDING: stance_w * exp(-((w - w0)/sigma)^2),
                                   # w = sideways foot distance in the torso frame, w0 = rest-pose width (12 cm on e1).
                                   # Why: the only posture term (0.3*exp(-|q_err|^2/1.0)) has sigma 1 rad, so spreading both
                                   # legs 23 deg cost ~0.08/step; walk_e1 stood with its feet 29 cm apart (2.4x hip width)
                                   # because a wide base earns the tilt/heading terms and saves gyro/action penalties.
        stance_sigma=0.03,         # m, width of that kernel
        ref_side=0.0,              # gain: reference sideways leg sweep on the abduction joint (MJCF "hip-yaw") for vy
                                   # commands (sidestepping); 1 = foot sweep matches the commanded lateral speed
        min_width=0.07,            # m: feet closer than this sideways (torso frame) are penalised ...
        arm_contact_w=0.0,         # penalty per arm<->body contact (needs self_collision="arms"), see _arm_touch
        min_width_w=0.0,           # ... by min_width_w per cm below it. Walking trains with self-collision OFF, so a
                                   # sidestep could pass one foot through the other; this keeps the feet apart.
        **kw,
    ):
        super().__init__(xml_path=xml_path, episode_s=episode_s, max_push_bw=max_push_bw, **kw)
        if not hasattr(self, 'arm_pose_w'):
            raise RuntimeError('humanoid_env.py is out of date: copy ALL .py files from the latest download together.')
        m, d = self.model, self.data
        self.gait_period, self.stance_frac, self.swing_height = gait_period, stance_frac, swing_height
        self.vx_range, self.vy_range, self.yaw_range = vx_range, vy_range, yaw_range
        self.stand_prob, self.cmd_interval, self.cmd_scale = stand_prob, tuple(cmd_interval), cmd_scale
        self.stride_w, self.min_stride, self.min_air, self.contact_w = stride_w, min_stride, min_air, contact_w
        self.foot_down_h = foot_down_h
        self.slip_w, self.near_h, self.swing_w = slip_w, near_h, swing_w
        self.sway_w, self.sway_amp, self.foot_track_w, self.vel_sigma = sway_w, sway_amp, foot_track_w, vel_sigma
        self.ref_roll, self.ref_lift, self.ref_stride, self.ref_sway_lead = ref_roll, ref_lift, ref_stride, ref_sway_lead
        self.ref_arm_down, self.ref_arm_swing = ref_arm_down, ref_arm_swing
        self.joint_energy_w = joint_energy_w
        self.ref_turn, self.flight_w, self.cmd_mix, self.inplace_step_w = ref_turn, flight_w, cmd_mix, inplace_step_w
        self.ref_side, self.min_width, self.min_width_w = ref_side, min_width, min_width_w
        self.arm_contact_w = arm_contact_w
        self.arm_track_w, self.arm_track_sigma, self.arm_track_stand = arm_track_w, arm_track_sigma, arm_track_stand
        # v7c penalised arm-roll too and lost most of the arm swing -> optionally keep the swing joint out
        self._fidget_idx = np.array([i for i, n in enumerate(self.joint_names)
                                     if ("arm" in n or "hip-yaw" in n) and not (energy_skip_arm_roll and "arm-roll" in n)], dtype=int)
        self._last_ref = np.zeros(self.nu)
        J = self.joint_names.index
        self._jref = {k: [J(f"{s}-{k}") for s in ("left", "right")]
                      for k in ("hip-roll", "ankle-roll", "hip-pitch", "knee", "ankle-pitch")}
        # NOTE descriptor2 naming: "<side>-hip-roll" turns about the VERTICAL axis (true yaw) and "<side>-hip-yaw" about
        # the FORWARD axis (true roll / abduction). The turning reference therefore drives "hip-roll".
        self._jyaw = [J(f"{s}-hip-roll") for s in ("left", "right")]
        # sidestep reference: measured on e1 - +0.2 rad on EITHER leg's "hip-yaw" (true abduction axis) moves that foot
        # 4.8 cm toward the robot's RIGHT, and ankle-roll = -hip-yaw keeps the sole flat (0.5 deg residual tilt).
        self._jabd = [J(f"{s}-hip-yaw") for s in ("left", "right")]
        self._jaroll = [J(f"{s}-ankle-roll") for s in ("left", "right")]
        self._jarm = {k: [J(f"{s}-arm-{k}") for s in ("left", "right")] for k in ("pitch", "roll")}
        self._jtrack = self._jarm["roll"] + (self._jarm["pitch"] if arm_track_pitch else [])
        self.leg_len = 0.137                  # thigh + shank (m), descriptor2

        # State is still the nominal standing pose here (parent __init__ ended with mj_forward).
        self.foot_z0 = d.xipos[self.feet, 2].copy()
        self.stance_w, self.stance_sigma = stance_w, stance_sigma
        self.stance_w0 = self._stance_width()
        self.foot_geoms = [int(m.body_geomadr[b]) for b in self.feet]
        if forward is None:
            lat = (d.xipos[self.feet[0]] - d.xipos[self.feet[1]])[:2]   # right foot -> left foot
            lat /= np.linalg.norm(lat)
            fwd = np.array([lat[1], -lat[0], 0.0])                        # forward = left x up
            self.forward_detected = True
        else:
            fwd = np.array(AXES[forward], dtype=float)
            self.forward_detected = False
        # base frame == world frame in the nominal pose, so this is also the forward axis in the base frame
        self.fwd_b = fwd

        self.heading_in_obs = heading_in_obs
        self.ref_yaw, self.ref_pos = 0.0, np.zeros(2)
        self.yaw_err, self.cross_track = 0.0, 0.0
        self.fixed_cmd = None
        self.cmd = np.zeros(3)
        self.phase = 0.0
        self.standing = True
        self.observation_space = spaces.Box(-np.inf, np.inf, (11 + 3 * self.nu + int(heading_in_obs),), np.float32)

    # ------------------------------------------------------------------ commands
    def set_cmd_scale(self, s):
        self.cmd_scale = float(s)

    def set_command(self, vx, vy, yaw):
        """Fix the command (used by eval). Pass None to go back to random commands."""
        self.fixed_cmd = None if vx is None else np.array([vx, vy, yaw], dtype=float)
        self._sample_command()

    def _sample_command(self):
        rng = self.np_random
        if self.fixed_cmd is not None:
            self.cmd = self.fixed_cmd.copy()
        elif rng.random() < self.stand_prob:
            self.cmd = np.zeros(3)
        else:
            s = self.cmd_scale
            if self.cmd_mix:
                self._sample_mode(rng, s)
                self.standing = bool(abs(self.cmd[0]) < 0.03 and abs(self.cmd[1]) < 0.03 and abs(self.cmd[2]) < 0.1)
                self.next_cmd_t = self.data.time + rng.uniform(*self.cmd_interval)
                return
            self.cmd = np.array([rng.uniform(*self.vx_range) * s,
                                 rng.uniform(*self.vy_range) * s,
                                 rng.uniform(*self.yaw_range) * s])
        self.standing = bool(abs(self.cmd[0]) < 0.03 and abs(self.cmd[1]) < 0.03 and abs(self.cmd[2]) < 0.1)
        if self.standing:
            self.cmd[:] = 0.0
        self.next_cmd_t = self.data.time + rng.uniform(*self.cmd_interval)

    # ------------------------------------------------------------------ helpers
    def _stance_width(self):
        """Sideways distance between the two foot COMs, in the torso frame (CAD x axis = left/right)."""
        d = self.data
        v = d.xmat[self.base].reshape(3, 3).T @ (d.xipos[self.feet[0]] - d.xipos[self.feet[1]])
        return float(abs(v[0]))

    def _sample_mode(self, rng, s):
        """Command modes so every skill gets practised: fwd (vx>0, small yaw), back (vx<0), spin (turn in place),
        arc (walk forward while turning), stand. Magnitudes are scaled by the curriculum factor s."""
        modes = list(self.cmd_mix.keys())
        p = np.array([self.cmd_mix[k] for k in modes], dtype=float)
        mode = modes[rng.choice(len(modes), p=p / p.sum())]
        vmax, vmin, ymax = self.vx_range[1] * s, self.vx_range[0] * s, self.yaw_range[1] * s
        sgn = rng.choice([-1.0, 1.0])
        if mode == "fwd":
            self.cmd = np.array([rng.uniform(0.3 * vmax, vmax), 0.0, rng.uniform(-0.1, 0.1)])
        elif mode == "back":
            self.cmd = np.array([rng.uniform(vmin, 0.3 * vmin), 0.0, rng.uniform(-0.1, 0.1)])
        elif mode == "spin":
            self.cmd = np.array([0.0, 0.0, sgn * rng.uniform(0.3 * ymax, ymax)])
        elif mode == "side":     # sidestep: lateral speed, no forward speed, tiny yaw
            ymx = self.vy_range[1] * s
            self.cmd = np.array([0.0, sgn * rng.uniform(0.4 * ymx, ymx), rng.uniform(-0.05, 0.05)])
        elif mode == "arc":
            self.cmd = np.array([rng.uniform(0.3 * vmax, vmax), 0.0, sgn * rng.uniform(0.3 * ymax, ymax)])
        else:
            self.cmd = np.zeros(3)

    def _foot_contacts(self):
        if self.foot_down_h is not None:
            # height-based: with any action noise the feet bounce by fractions of a mm and lose exact contact,
            # which would count as "steps" and as flight (hops) while Johnny is really standing on them
            return np.array([self._geom_bottom(g) < self.foot_down_h for g in self.foot_geoms])
        d, c = self.data, np.zeros(2, dtype=bool)
        for k in range(d.ncon):
            g1, g2 = int(d.contact[k].geom1), int(d.contact[k].geom2)
            for i, g in enumerate(self.foot_geoms):
                if (g1 == g and g2 == self.floor) or (g2 == g and g1 == self.floor):
                    c[i] = True
        return c

    def _heading(self):
        R = self.data.xmat[self.base].reshape(3, 3)
        f = R @ self.fwd_b
        f[2] = 0.0
        f /= np.linalg.norm(f) + 1e-9
        lat = np.array([-f[1], f[0], 0.0])        # z x forward = left
        return R, f, lat

    def _desired_stance(self):
        if self.standing:
            return np.ones(2, dtype=bool)
        ph = (self.phase + np.array([0.0, 0.5])) % 1.0   # left, right (right is half a cycle behind)
        return ph < self.stance_frac

    def _arm_touch(self):
        """# contacts between an arm geom and the rest of the robot (needs self_collision='arms'), max 3."""
        ag = getattr(self, "arm_geoms", None)
        if not ag or self.arm_contact_w <= 0:
            return 0
        n = 0
        for c in self.data.contact[:self.data.ncon]:
            if c.geom1 == self.floor or c.geom2 == self.floor:
                continue
            if (c.geom1 in ag) != (c.geom2 in ag):
                n += 1
        return min(n, 3)

    def _obs(self):
        d = self.data
        R = d.xmat[self.base].reshape(3, 3)
        grav = -R[2, :]
        gyro = d.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()
        q = d.qpos[self.qadr] - self.q_default
        qd = d.qvel[self.dadr].copy()
        if self.obs_noise:
            rn = self.np_random.normal
            grav = grav + rn(0, 0.02, 3)
            gyro = gyro + rn(0, 0.05, 3)
            q = q + rn(0, 0.01, self.nu)
            qd = qd + rn(0, 0.1, self.nu)
        clock = np.array([np.sin(2 * np.pi * self.phase), np.cos(2 * np.pi * self.phase)])
        if self.standing:
            clock[:] = 0.0
        parts = [grav, 0.25 * gyro, self.cmd * np.array([4.0, 4.0, 1.0]),
                 q, 0.05 * qd, self.prev_action, clock]
        if self.heading_in_obs:
            h = self.yaw_err + (self.np_random.normal(0, 0.02) if self.obs_noise else 0.0)
            parts.append(np.array([np.clip(h, -1.0, 1.0)]))
        obs = np.concatenate(parts)
        return np.nan_to_num(obs).astype(np.float32)

    def _ref_offsets(self):
        """Clock-driven reference gait (joint offsets added to the rest pose; the policy's action is a residual on top).

        Found by hand on descriptor2: hip roll +r with ankle roll -r on both legs shifts the COM ~2 cm onto the LEFT foot,
        after which the right foot can be lifted while balanced. Per leg (phase p, left = phi, right = phi + 0.5):
          stance (p < stance_frac): thigh sweeps front -> back (hip pitch -A -> +A) and pushes the body forward,
          swing: knee bends ref_lift*sin(pi*s), hip flexes half of that, thigh returns back -> front;
          ankle pitch = -(hip + knee) keeps the foot parallel to the floor.
        A = ref_stride * |vx| * period / (2 * leg length) so the stride matches the commanded speed.
        """
        q = np.zeros(self.nu)
        # arms: the MJCF rest pose is a T-pose (arms straight out sideways). arm-pitch +1.4 (left) / -1.4 (right)
        # hangs them at the sides (hand 10.6 cm below the shoulder, no contact with the body); with the arms down,
        # arm-roll swings them fore-aft (negative roll = hand forward).
        q[self._jarm["pitch"][0]], q[self._jarm["pitch"][1]] = self.ref_arm_down, -self.ref_arm_down
        if self.standing or (self.ref_roll == 0 and self.ref_lift == 0 and self.ref_stride == 0):
            self._last_ref = q
            return q
        thigh = [0.0, 0.0]
        sf = self.stance_frac
        A = float(np.clip(self.ref_stride * self.cmd[0] * self.gait_period / (2 * self.leg_len), -0.5, 0.5))
        sway = self.ref_roll * np.sin(2 * np.pi * (self.phase - self.ref_sway_lead))   # + = weight on the left foot
        for leg, off in enumerate((0.0, 0.5)):
            p = (self.phase + off) % 1.0
            if p < sf:
                th, lift = -A + 2 * A * (p / sf), 0.0
            else:
                s = (p - sf) / (1 - sf)
                th, lift = A - 2 * A * (3 * s ** 2 - 2 * s ** 3), np.sin(np.pi * s)
            thigh[leg] = th
            knee = self.ref_lift * lift
            hip = th - 0.5 * knee
            q[self._jref["hip-pitch"][leg]] = hip
            q[self._jref["knee"][leg]] = knee
            q[self._jref["ankle-pitch"][leg]] = -(hip + knee)
            q[self._jref["hip-roll"][leg]] = sway
            q[self._jref["ankle-roll"][leg]] = -sway
        # turning: per cycle the pelvis must rotate yaw_cmd * period. A planted foot stays fixed in the world, so while
        # the pelvis turns over it the hip yaw (foot relative to pelvis) sweeps +Y -> -Y during stance and the swing
        # leg resets it -Y -> +Y, the same pattern as the thigh: Y = ref_turn * yaw_cmd * stance_frac * period / 2.
        if self.ref_turn:
            Y = float(np.clip(self.ref_turn * self.cmd[2] * sf * self.gait_period / 2, -0.35, 0.35))
            for leg, off in enumerate((0.0, 0.5)):
                p = (self.phase + off) % 1.0
                if p < sf:
                    yv = Y - 2 * Y * (p / sf)
                else:
                    s = (p - sf) / (1 - sf)
                    yv = -Y + 2 * Y * (3 * s ** 2 - 2 * s ** 3)
                q[self._jyaw[leg]] += yv
        # sidestepping: like the thigh sweep but sideways. While planted, the foot moves (relative to the hip) opposite
        # to the body: for vy > 0 (left) it sweeps from +L (left of the hip) to -L, the swing leg brings it back -L -> +L.
        # L = ref_side * vy * period / 2 in metres -> abduction angle L / 0.24 m/rad. hip-yaw + = foot to the right, so
        # hip-yaw = -angle on both legs, ankle-roll = +angle keeps the sole flat.
        if self.ref_side and abs(self.cmd[1]) > 1e-3:
            Lr = float(np.clip(self.ref_side * self.cmd[1] * self.gait_period / 2 / 0.24, -0.25, 0.25))
            for leg, off in enumerate((0.0, 0.5)):
                p = (self.phase + off) % 1.0
                if p < sf:
                    lv = Lr - 2 * Lr * (p / sf)
                else:
                    s = (p - sf) / (1 - sf)
                    lv = -Lr + 2 * Lr * (3 * s ** 2 - 2 * s ** 3)
                q[self._jabd[leg]] += -lv
                q[self._jaroll[leg]] += lv
        # human counter-swing: the left arm goes forward with the right leg. Right leg forward = its thigh angle < 0,
        # left hand forward = left arm-roll < 0, so left roll = gain * right thigh angle (and vice versa).
        q[self._jarm["roll"][0]] = self.ref_arm_swing * thigh[1]
        q[self._jarm["roll"][1]] = self.ref_arm_swing * thigh[0]
        self._last_ref = q
        return q

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)       # resets sim, pushes, prev_action, ...
        self.phase = 0.0
        self._sample_command()
        self.prev_foot_xy = self.data.xipos[self.feet, :2].copy()
        self.prev_down = np.ones(2, dtype=bool)
        self.liftoff_xy = self.data.xipos[self.feet, :2].copy()
        self.air_t = np.zeros(2)
        self.n_steps_taken, self.stride_log = 0, []
        _, f, _ = self._heading()
        self.ref_yaw = float(np.arctan2(f[1], f[0]))
        self.ref_pos = self.data.subtree_com[self.base][:2].copy()
        self.yaw_err, self.cross_track = 0.0, 0.0
        return self._obs(), {}

    def step(self, action):
        m, d = self.model, self.data
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.a_filt = self.action_filter * a + (1.0 - self.action_filter) * self.a_filt   # EMA low-pass
        desired = self.q_default + self._ref_offsets() + self.scale_vec * self.a_filt
        max_d = self.max_ctrl_speed * self.control_dt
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
        self.phase = 0.0 if self.standing else (self.phase + self.control_dt / self.gait_period) % 1.0

        # ---- measurements in the heading frame ----
        R, f, lat = self._heading()
        up_z = float(R[2, 2])
        tilt = float(np.arccos(np.clip(up_z, -1.0, 1.0)))
        com = d.subtree_com[self.base].copy()
        v = (com - self.prev_com) / self.control_dt
        self.prev_com = com
        vx, vy = float(v[:2] @ f[:2]), float(v[:2] @ lat[:2])

        # virtual reference walker: follows the command exactly; along-track lag is ignored,
        # heading error and lateral (cross-track) offset from it are what we reward keeping small
        dt = self.control_dt
        yaw = float(np.arctan2(f[1], f[0]))
        self.ref_yaw = _wrap(self.ref_yaw + self.cmd[2] * dt)
        f_ref = np.array([np.cos(self.ref_yaw), np.sin(self.ref_yaw)])
        l_ref = np.array([-f_ref[1], f_ref[0]])
        self.ref_pos = self.ref_pos + (self.cmd[0] * f_ref + self.cmd[1] * l_ref) * dt
        e = com[:2] - self.ref_pos
        self.ref_pos = self.ref_pos + f_ref * float(e @ f_ref)      # snap along-track error to zero
        self.cross_track = float(e @ l_ref)
        self.yaw_err = float(_wrap(yaw - self.ref_yaw))
        gyro = d.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()
        yaw_rate = float((R @ gyro)[2])
        q_err = d.qpos[self.qadr] - self.q_default

        contact = self._foot_contacts()
        want = self._desired_stance()
        foot_xy = d.xipos[self.feet, :2].copy()
        foot_v = (foot_xy - self.prev_foot_xy) / self.control_dt
        self.prev_foot_xy = foot_xy
        clearance = d.xipos[self.feet, 2] - self.foot_z0

        # ---- stride reward (event-based, paid on the touchdown step) ----
        # A foot that lifts off, stays in the air >= min_air and lands further forward earns
        # stride_w * clip(forward step / stride target, 0, 1). Stride target (same foot) = commanded speed x gait
        # period, at least min_stride. Rewards real, measurable steps; a micro-hop (too short in the air) or a
        # shuffle (lands where it took off) earns nothing. Backward commands count backward steps.
        r_stride = 0.0
        for i in range(2):
            if self.prev_down[i] and not contact[i]:
                self.liftoff_xy[i] = foot_xy[i]
                self.air_t[i] = 0.0
            elif not contact[i]:
                self.air_t[i] += self.control_dt
            elif contact[i] and not self.prev_down[i]:
                step_fwd = float((foot_xy[i] - self.liftoff_xy[i]) @ f[:2])
                if self.air_t[i] >= self.min_air and not self.standing:
                    if abs(self.cmd[0]) < 0.03:
                        # stepping in place (turn on the spot): a clean step counts, but drifting away does not
                        r_stride += self.inplace_step_w * float(abs(step_fwd) < 0.03)
                    else:
                        target = max(self.min_stride, abs(self.cmd[0]) * self.gait_period)
                        r_stride += float(np.clip(np.sign(self.cmd[0]) * step_fwd / target, 0.0, 1.0))
                    self.n_steps_taken += 1
                    self.stride_log.append(step_fwd)
        self.prev_down = contact.copy()

        near_speed = 0.0
        if self.slip_w > 0:
            near_speed = float(sum(np.linalg.norm(foot_v[i]) for i, g in enumerate(self.foot_geoms)
                                   if self._geom_bottom(g) < self.near_h))
        swing = ~want
        r_lin = np.exp(-((vx - self.cmd[0]) ** 2 + (vy - self.cmd[1]) ** 2) / self.vel_sigma ** 2)

        # ---- gait guidance (dense) ----
        # walk_v6b stood still: lifting a foot first needs the COM shifted over the other foot, which random noise
        # rarely finds. sway: the COM's lateral offset from the feet midpoint should follow the clock, +sway_amp
        # (over the left foot) mid left-stance and -sway_amp mid right-stance. foot track: the swing foot's lowest
        # point follows swing_height*sin(pi*s) over its swing (s = 0..1), the planted foot stays at 0.
        r_sway, r_track = 0.0, 0.0
        if not self.standing and (self.sway_w > 0 or self.foot_track_w > 0):
            mid = 0.5 * (d.xipos[self.feet[0]][:2] + d.xipos[self.feet[1]][:2])
            lat_off = float((com[:2] - mid) @ lat[:2])
            lat_target = self.sway_amp * np.sin(2 * np.pi * (self.phase - 0.05))
            r_sway = float(np.exp(-((lat_off - lat_target) / 0.015) ** 2))
            err = 0.0
            for i, off in enumerate((0.0, 0.5)):
                ph = (self.phase + off) % 1.0
                h_ref = 0.0 if ph < self.stance_frac else \
                    self.swing_height * np.sin(np.pi * (ph - self.stance_frac) / (1 - self.stance_frac))
                err += (max(self._geom_bottom(self.foot_geoms[i]), 0.0) - h_ref) ** 2
            r_track = float(np.exp(-err / 0.01 ** 2))
        r_yaw = np.exp(-((yaw_rate - self.cmd[2]) ** 2) / 0.3 ** 2)
        r_contact = float(np.mean(contact == want))
        other = contact[::-1]                       # a foot only earns clearance reward if the OTHER foot is planted
        r_swing = 0.0 if self.standing else float(np.sum(swing * other * np.clip(clearance / self.swing_height, 0, 1)) / 2)
        flight = not bool(contact.any())            # both feet airborne = hopping
        r_prog = float(np.clip(vx / self.cmd[0], 0.0, 1.0)) if abs(self.cmd[0]) > 0.05 else 0.0   # gradient toward moving (works for backward too)
        r_turn = float(np.clip(yaw_rate / self.cmd[2], 0.0, 1.0)) if abs(self.cmd[2]) > 0.1 else 0.0

        # arm swing tracking: run_v1 cancelled about half of the reference counter-swing through its residual (the 0.02
        # arm-pose penalty is too weak to stop it). r_arm = exp(-sum over both arm-roll joints (q - q_ref)^2 / 0.15^2).
        r_arm = 0.0
        if self.arm_track_w > 0 and (self.arm_track_stand or not self.standing):
            jr = self._jtrack
            r_arm = float(np.exp(-np.sum((q_err[jr] - self._last_ref[jr]) ** 2) / self.arm_track_sigma ** 2))
        reward = (
            self.arm_track_w * r_arm
            + 2.0 * r_lin
            + 1.0 * r_yaw
            + self.contact_w * r_contact
            + self.stride_w * r_stride
            + self.sway_w * r_sway
            + self.foot_track_w * r_track
            + 1.5 * np.exp(-(self.yaw_err / 0.15) ** 2)      # keep heading (~9 deg scale)
            + 1.0 * np.exp(-(self.cross_track / 0.05) ** 2)  # stay on the line (5 cm scale)
            + self.swing_w * r_swing
            + 1.0 * r_prog
            + 0.5 * r_turn
            - self.flight_w * float(flight)
            + 0.5 * np.exp(-(tilt / 0.25) ** 2)
            + 0.3 * np.exp(-np.sum((q_err * self.pose_mask) ** 2) / 1.0)
            + (self.stance_w * np.exp(-((self._stance_width() - self.stance_w0) / self.stance_sigma) ** 2) if self.standing else 0.0)
            - 5.0 * np.sum(contact * np.sum(foot_v ** 2, axis=1))      # no sliding while planted
            # no shuffling: walk_v6 moved at the commanded speed with ZERO steps - feet lifted 1-2 mm, knees straight,
            # sliding forward ~0.1 m/s. Any foot within near_h of the floor that moves horizontally is penalised
            # linearly, so the only cheap way forward is to lift the foot clear (swing) and keep the planted foot still.
            - self.slip_w * near_speed
            - self.min_width_w * 100.0 * max(0.0, self.min_width - self._stance_width())   # feet must not cross / overlap
            - 0.5 * float(v[2]) ** 2
            - 0.02 * np.sum(gyro[:2] ** 2)
            - self.action_rate_w * np.mean((a - self.prev_action) ** 2)
            - self.action_accel_w * np.mean((a - 2 * self.prev_action + self.prev_action2) ** 2)
            - 0.0005 * np.sum(d.qvel[self.dadr] ** 2)
            - self.arm_pose_w * np.sum((q_err - self._last_ref)[self.arm_idx] ** 2)     # arms near the reference pose
            - 0.01 * np.sum((d.actuator_force / self.force_limit) ** 2)
            # walk_v7b spent ~1-1.5 Nm on each arm joint and ~1 Nm on hip-yaw (arms fidgeting in pitch/elbow, legs
            # twisting to steer): penalise mechanical power on those joints only, so the arm swing stays cheap but
            # pointless motion costs. W = sum over arm + hip-yaw joints of |tau * qdot|.
            - self.joint_energy_w * float(np.sum(np.abs(d.actuator_force[self._fidget_idx] * d.qvel[self.dadr][self._fidget_idx])))
            # arms must not touch the torso/legs (exact-mesh check of omni_e1t: right elbow pressed 6 mm into the hip
            # bracket while standing): penalty per arm<->body contact, max 3 (only with self_collision='arms')
            - self.arm_contact_w * self._arm_touch()
        )
        fell = bool(up_z < 0.6 or com[2] < 0.6 * self.h0 or not np.isfinite(d.qpos).all())
        if fell:
            reward -= 5.0
        self.prev_action2 = self.prev_action
        self.prev_action = a
        truncated = (not fell) and self.steps >= self.max_steps
        info = {"fell": fell, "tilt": tilt, "vx": vx, "vy": vy, "yaw_rate": yaw_rate,
                "cmd_vx": float(self.cmd[0]), "cmd_vy": float(self.cmd[1]), "cmd_yaw": float(self.cmd[2]),
                "heading_err": self.yaw_err, "cross_track": self.cross_track, "flight": flight,
                "r_stride": r_stride, "r_sway": r_sway, "r_track": r_track, "double": bool(contact.all()), "single": bool(contact[0] != contact[1])}
        return self._obs(), float(reward), fell, truncated, info


def sanity_check(xml):
    env = WalkEnv(xml, max_push_bw=0.0, obs_noise=False, randomize=False)
    print(f"forward axis (world, nominal pose): {env.fwd_b[:2]}  "
          f"({'auto-detected from foot positions' if env.forward_detected else 'user-specified'})")
    print(f"obs dim={env.observation_space.shape[0]} act dim={env.action_space.shape[0]} "
          f"gait period={env.gait_period}s stance={env.stance_frac}")
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape, f"obs {obs.shape} != space {env.observation_space.shape}"
    env.set_command(0.0, 0.0, 0.0)
    for _ in range(100):
        env.step(np.zeros(env.nu))
    print("zero command, zero action, 2 s: tilt =", round(float(np.degrees(env.step(np.zeros(env.nu))[4]['tilt'])), 1), "deg")


if __name__ == "__main__":
    sanity_check(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_XML)
