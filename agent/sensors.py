"""INA226 power monitor and BNO085 IMU drivers (+ mocks). Each returns a plain dict for telemetry."""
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


class BNO085:
    """Polls the Adafruit CircuitPython driver in a background thread (its reads block)."""

    def __init__(self, address=0x4A):
        import board, busio
        from adafruit_bno08x import BNO_REPORT_ACCELEROMETER, BNO_REPORT_GYROSCOPE, BNO_REPORT_ROTATION_VECTOR
        from adafruit_bno08x.i2c import BNO08X_I2C
        i2c = busio.I2C(board.SCL, board.SDA, frequency=400000)
        self.dev = BNO08X_I2C(i2c, address=address)
        for r in (BNO_REPORT_ROTATION_VECTOR, BNO_REPORT_GYROSCOPE, BNO_REPORT_ACCELEROMETER):
            self.dev.enable_feature(r)
        self.last = dict(ok=False)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            try:
                x, y, z, w = self.dev.quaternion  # Adafruit order: i, j, k, real
                r, p, yw = quat_to_rpy(w, x, y, z)
                self.last = dict(ok=True, quat=[w, x, y, z], rpy_deg=[math.degrees(a) for a in (r, p, yw)],
                                 gyro=list(self.dev.gyro), accel=list(self.dev.acceleration))
            except Exception as e:  # keep the agent alive if the IMU glitches
                self.last = dict(ok=False, error=str(e))
                time.sleep(0.2)
            time.sleep(0.01)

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
