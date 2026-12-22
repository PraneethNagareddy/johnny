"""Push-recovery environment for the 18-DOF STS3215 humanoid (MuJoCo + Gymnasium).

Run this file directly for a sanity check of the MJCF:
    python humanoid_env.py descriptor2.xml
"""
import sys
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from repo_paths import resolve_xml

DEFAULT_XML = str(Path(__file__).with_name("descriptor2.xml"))
BASE_BODY = "base_link"
FOOT_BODIES = ("left_foot_1", "right_foot_1")
FLOOR_GEOM = "floor"
GYRO_SENSOR = "imu_gyro"


def _id(model, obj, name):
    i = mujoco.mj_name2id(model, obj, name)
    if i < 0:
        raise ValueError(f"'{name}' not found in the MJCF")
    return i


class PushRecoveryEnv(gym.Env):
    """Stand still while being pushed at random bodies/points, in random directions.

    Action  : 18 values in [-1, 1] -> joint position targets = default + action_scale * action
              (rate-limited to max_ctrl_speed rad/s, like a real servo).
    Obs (60): gravity in base frame (3), gyro (3), joint pos error (18), joint vel (18),
              previous action (18).  Everything is available on the real robot (IMU + servo feedback).
    Pushes  : force applied at a random point of a random body (mass-weighted), random
              direction, magnitude expressed as a fraction of the robot's weight.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        xml_path=DEFAULT_XML,
        control_dt=0.02,          # policy at 50 Hz
        episode_s=10.0,
        action_scale=0.4,         # rad
        max_ctrl_speed=4.0,       # rad/s, target rate limit (STS3215 ~4-5 rad/s no load)
        self_collision=False,     # False: only robot<->floor collisions (much faster, no mesh-overlap forces)
        max_push_bw=0.4,          # max push force as a fraction of body weight
        push_min_frac=0.1,        # push magnitude ~ U(push_min_frac, 1) * max_push_bw * weight
        push_scale=1.0,           # curriculum multiplier on max_push_bw
        push_duration=(0.05, 0.20),
        push_interval=(1.0, 3.0),
        obs_noise=True,
        randomize=True,
        action_filter=1.0,        # EMA factor on actions (1 = off, 0.5 = smoother)
        action_rate_w=0.1,        # penalty on |a_t - a_t-1|^2
        action_accel_w=0.0,       # penalty on |a_t - 2a_t-1 + a_t-2|^2 (anti-jitter)
        free_arms=False,          # let the policy use the arms: no pose penalty on arm joints
        arm_action_scale=0.8,     # rad, action scale for arm joints when free_arms
        arm_pose_w=0.02,          # tiny penalty on arm deviation when free_arms (stops flailing)
        servo_speed=None,         # rad/s no-load speed -> torque-speed curve on every actuator (None = off)
        joint_damping=0.0,        # N m s/rad on every actuated joint (STS3215 back-EMF ~ 3 Nm / 4.7 rad/s = 0.64)
        armature=0.0,             # kg m^2, reflected rotor inertia of the servo gearbox (~0.01)
        frictionloss=0.0,         # N m, gear friction (~0.05)
        knee_min=None,            # lowest knee command in rad (0 = knees cannot bend backwards)
    ):
        super().__init__()
        xml_path = resolve_xml(xml_path)          # old absolute paths in saved run configs -> the repo
        m = self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        d = self.data = mujoco.MjData(m)

        self.control_dt = control_dt
        self.substeps = max(1, int(round(control_dt / m.opt.timestep)))
        self.max_steps = int(round(episode_s / control_dt))
        self.action_scale = action_scale
        self.max_ctrl_speed = max_ctrl_speed
        self.max_push_bw = max_push_bw
        self.push_min_frac = push_min_frac
        self.push_scale = push_scale
        self.push_duration = tuple(push_duration)
        self.push_interval = tuple(push_interval)
        self.obs_noise = obs_noise
        self.randomize = randomize
        self.action_filter, self.action_rate_w, self.action_accel_w = action_filter, action_rate_w, action_accel_w

        # ---- ids ----
        self.base = _id(m, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY)
        self.feet = [_id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in FOOT_BODIES]
        self.floor = _id(m, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM)
        self.gyro_adr = int(m.sensor_adr[_id(m, mujoco.mjtObj.mjOBJ_SENSOR, GYRO_SENSOR)])

        # ---- collision filtering: robot<->floor only (unless self_collision) ----
        if not self_collision:
            m.geom_contype[:] = 2
            m.geom_conaffinity[:] = 1
            m.geom_contype[self.floor] = 1
            m.geom_conaffinity[self.floor] = 1
        elif self_collision == "arms":
            # arms <-> rest of the robot + everything <-> floor; legs/torso never collide with each other (CAD brackets
            # overlap there by design). Bits: floor F=1, body B=2, arm A=4; contact iff (type1 & aff2) | (type2 & aff1).
            #   floor: type F, aff B|A   body: type B, aff F|A   arm: type A, aff F|B
            # Arm geoms = geoms on jointed shoulder/elbow links (brackets bolted to the torso belong to the torso).
            def link_of(b):
                while b > 0 and m.body_jntnum[b] == 0:
                    b = m.body_parentid[b]
                return b
            for g in range(m.ngeom):
                L = link_of(m.geom_bodyid[g]); nm = m.body(L).name
                arm = L > 0 and m.body_jntnum[L] > 0 and m.jnt_type[m.body_jntadr[L]] != mujoco.mjtJoint.mjJNT_FREE \
                    and any(k in nm for k in ("shoulder", "elbow", "eblow"))
                m.geom_contype[g], m.geom_conaffinity[g] = (4, 1 | 2) if arm else (2, 1 | 4)
            m.geom_contype[self.floor] = 1
            m.geom_conaffinity[self.floor] = 2 | 4
            self.arm_geoms = {g for g in range(m.ngeom) if m.geom_contype[g] == 4}
        self.base_friction = m.geom_friction[:, 0].copy()

        # ---- actuated joints, in actuator order ----
        self.nu = m.nu
        jid = m.actuator_trnid[:, 0]
        self.qadr = m.jnt_qposadr[jid]
        self.dadr = m.jnt_dofadr[jid]
        self.joint_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(j)) for j in jid]
        self.q_default = m.qpos0[self.qadr].copy()      # rest posture you tuned = qpos0
        self.ctrl_lo, self.ctrl_hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
        # servo joint dynamics: descriptor2 has none (no damping/armature/friction -> every leg joint is an undamped
        # spring, kp 17, 5-37 Hz), so tiny target noise made Johnny ring, hop off the floor and topple. The defaults
        # (0) keep old runs replayable; values are estimates until identified on a real servo.
        m.dof_damping[self.dadr] = joint_damping
        m.dof_armature[self.dadr] = armature
        m.dof_frictionloss[self.dadr] = frictionloss
        if knee_min is not None:
            for i, j in enumerate(jid):
                if "knee" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(j)) or ""):
                    self.ctrl_lo[i] = max(self.ctrl_lo[i], knee_min)
        self.force_limit = float(np.abs(m.actuator_forcerange).max()) or 3.0
        self.fr0 = m.actuator_forcerange.copy()
        self.servo_speed = servo_speed
        self.arm_idx = np.array([i for i, n in enumerate(self.joint_names) if 'arm' in n], dtype=int)
        self.pose_mask = np.ones(self.nu)
        self.scale_vec = np.full(self.nu, float(self.action_scale))
        self.arm_pose_w = arm_pose_w if free_arms else 0.0
        if free_arms:
            self.pose_mask[self.arm_idx] = 0.0
            self.scale_vec[self.arm_idx] = arm_action_scale

        # ---- reference quantities from the nominal standing pose ----
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        self.h0 = float(d.subtree_com[self.base][2])
        self.com_off0 = d.subtree_com[self.base][:2] - self._feet_mid()[:2]
        self.total_mass = float(m.body_mass.sum())
        self.weight = self.total_mass * 9.81
        self.com0 = d.subtree_com[self.base].copy()
        lat = (d.xipos[self.feet[0]] - d.xipos[self.feet[1]])[:2]          # right foot -> left foot
        lat = lat / np.linalg.norm(lat)
        self.axis_f = np.array([lat[1], -lat[0], 0.0])                       # robot forward (world, nominal)
        self.axis_l = np.array([-self.axis_f[1], self.axis_f[0], 0.0])       # robot left
        self.foot_z0 = d.xipos[self.feet, 2].copy()
        self.foot_geoms = [int(m.body_geomadr[b]) for b in self.feet]
        self.robot_geoms = np.array([g for g in range(m.ngeom) if g != self.floor])

        # bodies that can be pushed (probability proportional to mass)
        idx = np.where(m.body_mass > 0.005)[0]
        self.push_bodies = idx[idx > 0]
        w = m.body_mass[self.push_bodies]
        self.push_p = w / w.sum()

        self.observation_space = spaces.Box(-np.inf, np.inf, (6 + 3 * self.nu,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (self.nu,), np.float32)
        self.push = None

    # ------------------------------------------------------------------ helpers
    def set_push_scale(self, s):
        self.push_scale = float(s)

    def _geom_bottom(self, g):
        """World height of the lowest point of geom g (exact for meshes, bounding sphere otherwise)."""
        m, d = self.model, self.data
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            return float(d.geom_xpos[g][2] - m.geom_rbound[g])
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        return float(np.min(v @ d.geom_xmat[g].reshape(3, 3)[2]) + d.geom_xpos[g][2])

    def _feet_mid(self):
        return 0.5 * (self.data.xipos[self.feet[0]] + self.data.xipos[self.feet[1]])

    def _foot_contacts(self):
        d, c = self.data, np.zeros(2, dtype=bool)
        for k in range(d.ncon):
            g1, g2 = int(d.contact[k].geom1), int(d.contact[k].geom2)
            for i, g in enumerate(self.foot_geoms):
                if (g1 == g and g2 == self.floor) or (g2 == g and g1 == self.floor):
                    c[i] = True
        return c

    def _servo_limits(self):
        """Torque-speed curve: available torque falls linearly to 0 at servo_speed (per substep)."""
        if self.servo_speed is None:
            return
        qd = self.data.qvel[self.dadr]
        self.model.actuator_forcerange[:, 1] = self.fr0[:, 1] * np.clip(1.0 - qd / self.servo_speed, 0.0, 1.0)
        self.model.actuator_forcerange[:, 0] = self.fr0[:, 0] * np.clip(1.0 + qd / self.servo_speed, 0.0, 1.0)

    def push_info(self):
        """(world point, force vector) of the active push, or None (for visualisation)."""
        if self.push is None:
            return None
        d, p = self.data, self.push
        point = d.xipos[p["body"]] + d.ximat[p["body"]].reshape(3, 3) @ p["local"]
        return point.copy(), p["force"].copy()

    def _start_push(self):
        rng = self.np_random
        body = int(rng.choice(self.push_bodies, p=self.push_p))
        az, el = rng.uniform(0, 2 * np.pi), rng.uniform(-0.3, 0.3)
        direction = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        mag = rng.uniform(self.push_min_frac, 1.0) * self.max_push_bw * self.push_scale * self.weight
        self.push = dict(
            body=body,
            local=rng.uniform(-0.015, 0.015, 3),
            force=direction * mag,
            end=self.data.time + rng.uniform(*self.push_duration),
        )

    def _apply_push(self):
        d = self.data
        d.qfrc_applied[:] = 0.0
        if self.push is not None and d.time >= self.push["end"]:
            self.push = None
            self.next_push_t = d.time + self.np_random.uniform(*self.push_interval)
        if self.push is None and d.time >= self.next_push_t:
            self._start_push()
        if self.push is not None:
            point, force = self.push_info()
            mujoco.mj_applyFT(self.model, d, force, np.zeros(3), point, self.push["body"], d.qfrc_applied)

    def _obs(self):
        d = self.data
        R = d.xmat[self.base].reshape(3, 3)
        grav = -R[2, :]                                   # world gravity direction in base frame
        gyro = d.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()
        q = d.qpos[self.qadr] - self.q_default
        qd = d.qvel[self.dadr].copy()
        if self.obs_noise:
            rn = self.np_random.normal
            grav = grav + rn(0, 0.02, 3)
            gyro = gyro + rn(0, 0.05, 3)
            q = q + rn(0, 0.01, self.nu)
            qd = qd + rn(0, 0.1, self.nu)
        obs = np.concatenate([grav, 0.25 * gyro, q, 0.05 * qd, self.prev_action])
        return np.nan_to_num(obs).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        m.actuator_forcerange[:] = self.fr0
        if self.randomize:
            d.qpos[self.qadr] += self.np_random.uniform(-0.03, 0.03, self.nu)
            m.geom_friction[:, 0] = self.base_friction * self.np_random.uniform(0.5, 1.25)
        d.qpos[2] += 0.002
        self.target = self.q_default.copy()
        d.ctrl[:] = self.target
        self.prev_action = np.zeros(self.nu)
        self.prev_action2 = np.zeros(self.nu)
        self.a_filt = np.zeros(self.nu)
        self.steps = 0
        self.push = None
        self.next_push_t = self.np_random.uniform(0.5, 1.5)
        mujoco.mj_forward(m, d)
        self.prev_com = d.subtree_com[self.base].copy()
        return self._obs(), {}

    def step(self, action):
        m, d = self.model, self.data
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.a_filt = self.action_filter * a + (1.0 - self.action_filter) * self.a_filt   # EMA low-pass
        desired = self.q_default + self.scale_vec * self.a_filt
        max_d = self.max_ctrl_speed * self.control_dt
        self.target = np.clip(desired, self.target - max_d, self.target + max_d)
        self.target = np.clip(self.target, self.ctrl_lo, self.ctrl_hi)
        d.ctrl[:] = self.target
        for _ in range(self.substeps):
            self._apply_push()
            self._servo_limits()
            mujoco.mj_step(m, d)
        self.steps += 1

        R = d.xmat[self.base].reshape(3, 3)
        up_z = float(R[2, 2])
        tilt = float(np.arccos(np.clip(up_z, -1.0, 1.0)))
        com = d.subtree_com[self.base].copy()
        com_off = com[:2] - self._feet_mid()[:2] - self.com_off0
        v_com = (com[:2] - self.prev_com[:2]) / self.control_dt
        self.prev_com = com
        q_err = d.qpos[self.qadr] - self.q_default
        gyro = d.sensordata[self.gyro_adr:self.gyro_adr + 3]

        reward = (
            1.0 * np.exp(-(tilt / 0.25) ** 2)                       # stay upright
            + 1.0 * np.exp(-(np.linalg.norm(com_off) / 0.04) ** 2)  # COM over the feet
            + 0.5 * np.exp(-np.sum((q_err * self.pose_mask) ** 2) / 0.5)               # return to rest posture
            - self.action_rate_w * np.mean((a - self.prev_action) ** 2)
            - self.action_accel_w * np.mean((a - 2 * self.prev_action + self.prev_action2) ** 2)            # smooth actions
            - 0.0005 * np.sum(d.qvel[self.dadr] ** 2)
            - self.arm_pose_w * np.sum(q_err[self.arm_idx] ** 2)
            - 0.01 * np.sum((d.actuator_force / self.force_limit) ** 2)
            - 0.02 * np.sum(gyro ** 2)
            - 0.5 * np.sum(v_com ** 2)
        )
        fell = bool(up_z < 0.6 or com[2] < 0.6 * self.h0 or not np.isfinite(d.qpos).all())
        if fell:
            reward -= 5.0
        self.prev_action2 = self.prev_action
        self.prev_action = a
        truncated = (not fell) and self.steps >= self.max_steps
        info = {"fell": fell, "tilt": tilt}
        return self._obs(), float(reward), fell, truncated, info


# ---------------------------------------------------------------------- sanity check
def sanity_check(xml):
    env = PushRecoveryEnv(xml, max_push_bw=0.0, obs_noise=False, randomize=False)
    m, d = env.model, env.data
    print(f"bodies={m.nbody} geoms={m.ngeom} actuators={m.nu} total_mass={env.total_mass:.3f} kg "
          f"(weight {env.weight:.1f} N)  dt={m.opt.timestep}  substeps={env.substeps}")
    print(f"nominal COM height={env.h0:.3f} m, COM offset from feet midpoint (x,y)={env.com_off0.round(3)}")
    print("actuated joints:", ", ".join(env.joint_names))
    env.reset(seed=0)
    fell_at = None
    for i in range(150):                       # 3 s with zero action = hold rest posture
        _, _, term, _, info = env.step(np.zeros(env.nu))
        if term:
            fell_at = i
            break
    com = d.subtree_com[env.base]
    print("fell during 3 s hold:", f"yes, step {fell_at}" if fell_at is not None else "no",
          f"| tilt={np.degrees(info['tilt']):.1f} deg | COM height={com[2]:.3f} m")
    pairs = set()
    for c in d.contact[:d.ncon]:
        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1))
        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2))
        pairs.add((g1, g2))
    print("contacts at rest:")
    for p in sorted(pairs):
        print("   ", p)


if __name__ == "__main__":
    sanity_check(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_XML)
