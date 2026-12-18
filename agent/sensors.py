"""INA226 power monitor and ICM-45686 IMU drivers (+ mocks). Each returns a plain dict for telemetry."""
from __future__ import annotations

import math
import random
import threading
import time


class INA226:
    """Current from the shunt-voltage register directly (2.5 uV/LSB) so no calibration register is needed."""

    def __init__(self, bus=1, address=0x40, shunt_ohm=0.002):
        from smbus2 import SMBus
        self.bus, self.addr, self.r = SMBus(bus), address, shunt_ohm
        self._w(0x00, 0x4527)  # avg 16, 1.1 ms conversions, shunt+bus continuous
        self.energy_wh = 0.0
        self.t = time.monotonic()

    def _w(self, reg, val):
        self.bus.write_i2c_block_data(self.addr, reg, [val >> 8, val & 0xFF])

    def _r(self, reg):
        b = self.bus.read_i2c_block_data(self.addr, reg, 2)
        return (b[0] << 8) | b[1]

    def read(self):
        sh = self._r(0x01)
        if sh & 0x8000:
            sh -= 0x10000
        v = self._r(0x02) * 1.25e-3
        i = sh * 2.5e-6 / self.r
        now = time.monotonic(); self.energy_wh += v * i * (now - self.t) / 3600; self.t = now
        return dict(ok=True, bus_v=round(v, 3), current_a=round(i, 3), power_w=round(v * i, 2),
                    shunt_mv=round(sh * 2.5e-3, 3), energy_wh=round(self.energy_wh, 4))


class MockINA226:
    def __init__(self, load_fn=lambda: 0.0):
        self.load_fn, self.energy_wh, self.t, self.soc = load_fn, 0.0, time.monotonic(), 0.8

    def read(self):
        i = 0.35 + self.load_fn() + random.uniform(-0.02, 0.02)
        v = 10.5 + 2.0 * self.soc - 0.08 * i
        now = time.monotonic(); dt = now - self.t; self.t = now
        self.energy_wh += v * i * dt / 3600; self.soc -= i * dt / 3600 / 4.0
        return dict(ok=True, bus_v=round(v, 3), current_a=round(i, 3), power_w=round(v * i, 2),
                    shunt_mv=round(i * 2.0, 3), energy_wh=round(self.energy_wh, 4))


def quat_to_rpy(w, x, y, z):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def rpy_to_quat(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r/2), math.sin(r/2), math.cos(p/2), math.sin(p/2), math.cos(y/2), math.sin(y/2)
    return [cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy]


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return [w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2]


def qconj(q):
    return [q[0], -q[1], -q[2], -q[3]]


def qrotate(q, v):
    return qmul(qmul(q, [0.0, *v]), qconj(q))[1:]


class Mahony:
    """6-axis Mahony filter (gyro + accel). Roll/pitch are drift-free; yaw drifts (no magnetometer)."""

    def __init__(self, kp=1.0, ki=0.02):
        self.q = [1.0, 0.0, 0.0, 0.0]; self.kp, self.ki = kp, ki; self.ei = [0.0, 0.0, 0.0]

    def update(self, g, a, dt):
        w, x, y, z = self.q
        n = math.sqrt(sum(v * v for v in a))
        gx, gy, gz = g
        if n > 1e-6:
            ax, ay, az = (v / n for v in a)
            vx, vy, vz = 2 * (x * z - w * y), 2 * (w * x + y * z), w * w - x * x - y * y + z * z
            ex, ey, ez = ay * vz - az * vy, az * vx - ax * vz, ax * vy - ay * vx
            self.ei = [self.ei[0] + ex * dt, self.ei[1] + ey * dt, self.ei[2] + ez * dt]
            gx += self.kp * ex + self.ki * self.ei[0]; gy += self.kp * ey + self.ki * self.ei[1]; gz += self.kp * ez + self.ki * self.ei[2]
        h = 0.5 * dt
        w, x, y, z = (w + (-x * gx - y * gy - z * gz) * h, x + (w * gx + y * gz - z * gy) * h,
                      y + (w * gy - x * gz + z * gx) * h, z + (w * gz + x * gy - y * gx) * h)
        n = math.sqrt(w * w + x * x + y * y + z * z)
        self.q = [w / n, x / n, y / n, z / n]
        return self.q


class ICM45686:
    """TDK ICM-45686 6-axis IMU over I2C (smbus2) + Mahony fusion in a background thread at ~200 Hz.

    Register map (bank 0, per datasheet): ACCEL_DATA_X..Z 0x00-0x05, GYRO_DATA_X..Z 0x06-0x0B, TEMP 0x0C-0x0D,
    PWR_MGMT0 0x10, ACCEL_CONFIG0 0x1B, GYRO_CONFIG0 0x1C, WHO_AM_I 0x72 (= 0xE9).
    TODO(hardware): verify byte order - the driver auto-picks the order whose accel norm is ~1 g at rest.
    """
    ACC_FS = {0: 32, 1: 16, 2: 8, 3: 4, 4: 2}          # g
    GYR_FS = {0: 4000, 1: 2000, 2: 1000, 3: 500, 4: 250}  # dps

    def __init__(self, bus=1, address=0x68, acc_fs_sel=3, gyr_fs_sel=2, mount_rpy_deg=(0, 0, 0)):
        from smbus2 import SMBus
        self.bus, self.addr = SMBus(bus), address
        who = self.bus.read_byte_data(address, 0x72)
        self.who = who
        self.bus.write_byte_data(address, 0x1B, (acc_fs_sel << 4) | 0x08)  # accel FS, ODR 400 Hz
        self.bus.write_byte_data(address, 0x1C, (gyr_fs_sel << 4) | 0x08)  # gyro FS, ODR 400 Hz
        self.bus.write_byte_data(address, 0x10, 0x0F)                       # accel + gyro low-noise mode
        time.sleep(0.1)
        self.acc_lsb = self.ACC_FS[acc_fs_sel] / 32768.0 * 9.80665
        self.gyr_lsb = math.radians(self.GYR_FS[gyr_fs_sel] / 32768.0)
        self.little = self._pick_endian()
        # mounting: mount_rpy_deg = rotation of the sensor frame relative to base_link (R_BS).
        # body orientation q_WB = q_WS * conj(q_BS); body-frame vectors v_B = R_BS v_S
        r, p, y = (math.radians(a) for a in mount_rpy_deg)
        self.q_bs = rpy_to_quat(r, p, y)
        self.filt = Mahony()
        self.last = dict(ok=False, error="starting")
        threading.Thread(target=self._loop, daemon=True).start()

    def _raw(self):
        b = self.bus.read_i2c_block_data(self.addr, 0x00, 14)
        return b

    @staticmethod
    def _s16(lo, hi):
        v = lo | (hi << 8)
        return v - 65536 if v & 0x8000 else v

    def _decode(self, b, little):
        vals = [self._s16(b[i], b[i + 1]) if little else self._s16(b[i + 1], b[i]) for i in range(0, 14, 2)]
        acc = [v * self.acc_lsb for v in vals[0:3]]
        gyr = [v * self.gyr_lsb for v in vals[3:6]]
        temp = vals[6] / 128.0 + 25.0
        return acc, gyr, temp

    def _pick_endian(self):
        b = self._raw()
        norms = {le: abs(math.sqrt(sum(v * v for v in self._decode(b, le)[0])) - 9.81) for le in (True, False)}
        return min(norms, key=norms.get)

    def _loop(self):
        t = time.monotonic()
        while True:
            try:
                acc, gyr, temp = self._decode(self._raw(), self.little)
                now = time.monotonic(); dt = min(0.05, now - t); t = now
                qs = self.filt.update(gyr, acc, dt)
                w, x, y, z = qmul(qs, qconj(self.q_bs))
                gyr, acc = qrotate(self.q_bs, gyr), qrotate(self.q_bs, acc)
                r, p, yw = quat_to_rpy(w, x, y, z)
                self.last = dict(ok=True, chip="ICM-45686", who_am_i=hex(self.who), quat=[w, x, y, z],
                                 rpy_deg=[math.degrees(a) for a in (r, p, yw)], gyro=gyr, accel=acc, temp_c=round(temp, 1),
                                 note="yaw drifts (6-axis, no magnetometer)")
            except Exception as e:  # keep the agent alive if the IMU glitches
                self.last = dict(ok=False, error=str(e))
                time.sleep(0.2)
            time.sleep(0.004)

    def read(self):
        return self.last


class MockIMU:
    def __init__(self):
        self.t0 = time.monotonic()

    def read(self):
        t = time.monotonic() - self.t0
        r, p, y = 0.02 * math.sin(t * 0.7), 0.03 * math.sin(t * 0.5), 0.1 * math.sin(t * 0.05)
        cy, sy, cp, sp, cr, sr = math.cos(y/2), math.sin(y/2), math.cos(p/2), math.sin(p/2), math.cos(r/2), math.sin(r/2)
        q = [cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy]
        return dict(ok=True, quat=q, rpy_deg=[math.degrees(a) for a in (r, p, y)],
                    gyro=[random.gauss(0, 0.01) for _ in range(3)], accel=[random.gauss(0, 0.05), random.gauss(0, 0.05), 9.81])


class Unavailable:
    def __init__(self, why):
        self.why = why

    def read(self):
        return dict(ok=False, error=self.why)
