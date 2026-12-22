"""Feetech STS (STS3215) serial protocol — no vendor SDK needed.

Packet  host->servo : FF FF ID LEN INSTR PARAM... CHK      LEN = nparams + 2
        servo->host : FF FF ID LEN ERROR PARAM... CHK      CHK = ~(ID+LEN+INSTR/ERR+sum(params)) & 0xFF
Multi-byte registers are little-endian on STS servos. Some registers use sign-magnitude (bit 15 / 11 / 10 = sign).

`MockSerial` emulates a bus of STS3215s at the byte level (register files + a simple motion model), so the real
protocol code is exercised in --mock mode on the Mac.
"""
from __future__ import annotations

import math
import random
import threading
import time

PING, READ, WRITE, REG_WRITE, ACTION, RESET, SYNC_READ, SYNC_WRITE = 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x82, 0x83
BROADCAST = 0xFE
TICKS_PER_REV = 4096

# addr: (name, size, access, area, sign_bit or None, description)
REGISTERS = {
    0: ("firmware_major", 1, "R", "EEPROM", None, "Firmware major version"),
    1: ("firmware_minor", 1, "R", "EEPROM", None, "Firmware minor version"),
    3: ("servo_major", 1, "R", "EEPROM", None, "Servo main version"),
    4: ("servo_minor", 1, "R", "EEPROM", None, "Servo sub version"),
    5: ("id", 1, "RW", "EEPROM", None, "Servo ID (0-253). Changing it re-addresses the servo!"),
    6: ("baud_rate", 1, "RW", "EEPROM", None, "0=1M 1=500k 2=250k 3=128k 4=115.2k 5=76.8k 6=57.6k 7=38.4k"),
    7: ("return_delay", 1, "RW", "EEPROM", None, "Response delay, 2 us units"),
    8: ("response_level", 1, "RW", "EEPROM", None, "0 = reply only to READ/PING, 1 = reply to all"),
    9: ("min_angle_limit", 2, "RW", "EEPROM", None, "Min position, ticks (0 = no limit with max=0)"),
    11: ("max_angle_limit", 2, "RW", "EEPROM", None, "Max position, ticks"),
    13: ("max_temperature", 1, "RW", "EEPROM", None, "Over-temperature limit, deg C"),
    14: ("max_input_voltage", 1, "RW", "EEPROM", None, "0.1 V units"),
    15: ("min_input_voltage", 1, "RW", "EEPROM", None, "0.1 V units"),
    16: ("max_torque", 2, "RW", "EEPROM", None, "0-1000 (0.1 % of stall)"),
    18: ("phase", 1, "RW", "EEPROM", None, "Special function byte"),
    19: ("unloading_condition", 1, "RW", "EEPROM", None, "Protection bits that cut torque"),
    20: ("led_alarm", 1, "RW", "EEPROM", None, "Protection bits that flash the LED"),
    21: ("p_coefficient", 1, "RW", "EEPROM", None, "Position loop P"),
    22: ("d_coefficient", 1, "RW", "EEPROM", None, "Position loop D"),
    23: ("i_coefficient", 1, "RW", "EEPROM", None, "Position loop I"),
    24: ("min_startup_force", 2, "RW", "EEPROM", None, "Minimum output, 0.1 %"),
    26: ("cw_dead_zone", 1, "RW", "EEPROM", None, "ticks"),
    27: ("ccw_dead_zone", 1, "RW", "EEPROM", None, "ticks"),
    28: ("protection_current", 2, "RW", "EEPROM", None, "6.5 mA units"),
    30: ("angular_resolution", 1, "RW", "EEPROM", None, "Resolution divider"),
    31: ("position_offset", 2, "RW", "EEPROM", 11, "Zero offset, ticks (sign bit 11)"),
    33: ("mode", 1, "RW", "EEPROM", None, "0 position, 1 wheel (speed), 2 PWM, 3 step"),
    34: ("protective_torque", 1, "RW", "EEPROM", None, "Torque after overload protection, %"),
    35: ("protection_time", 1, "RW", "EEPROM", None, "Overload time before protection, 10 ms"),
    36: ("overload_torque", 1, "RW", "EEPROM", None, "Overload threshold, %"),
    37: ("speed_p", 1, "RW", "EEPROM", None, "Speed loop P"),
    38: ("overcurrent_time", 1, "RW", "EEPROM", None, "10 ms units"),
    39: ("speed_i", 1, "RW", "EEPROM", None, "Speed loop I"),
    40: ("torque_enable", 1, "RW", "SRAM", None, "0 off, 1 on, 128 = calibrate: present position becomes 2048"),
    41: ("acceleration", 1, "RW", "SRAM", None, "100 steps/s^2 units, 0 = max"),
    42: ("goal_position", 2, "RW", "SRAM", 15, "ticks"),
    44: ("goal_time", 2, "RW", "SRAM", None, "ms"),
    46: ("goal_speed", 2, "RW", "SRAM", None, "steps/s, 0 = max"),
    48: ("torque_limit", 2, "RW", "SRAM", None, "0-1000 (0.1 %)"),
    55: ("lock", 1, "RW", "SRAM", None, "EEPROM lock: 0 unlocked, 1 locked"),
    56: ("present_position", 2, "R", "SRAM", 15, "ticks"),
    58: ("present_speed", 2, "R", "SRAM", 15, "steps/s"),
    60: ("present_load", 2, "R", "SRAM", 10, "0.1 % of max torque"),
    62: ("present_voltage", 1, "R", "SRAM", None, "0.1 V"),
    63: ("present_temperature", 1, "R", "SRAM", None, "deg C"),
    64: ("async_write_flag", 1, "R", "SRAM", None, ""),
    65: ("status", 1, "R", "SRAM", None, "bit0 voltage, 1 sensor, 2 temperature, 3 current, 5 overload"),
    66: ("moving", 1, "R", "SRAM", None, "1 while moving"),
    69: ("present_current", 2, "R", "SRAM", 15, "6.5 mA units"),
}
STATUS_BITS = {0: "voltage", 1: "angle sensor", 2: "overheat", 3: "overcurrent", 5: "overload"}


def checksum(body: bytes) -> int:
    return (~sum(body)) & 0xFF


def packet(sid: int, instr: int, params: bytes = b"") -> bytes:
    body = bytes([sid, len(params) + 2, instr]) + params
    return b"\xff\xff" + body + bytes([checksum(body)])


def decode(raw: int, size: int, sign_bit: int | None) -> int:
    if sign_bit is not None and raw & (1 << sign_bit):
        return -(raw & ~(1 << sign_bit))
    return raw


def encode(value: int, size: int, sign_bit: int | None) -> bytes:
    if sign_bit is not None and value < 0:
        value = (-value) | (1 << sign_bit)
    return int(value).to_bytes(size, "little")


class StsError(IOError):
    pass


class StsBus:
    """One half-duplex STS bus (e.g. a FE-URT-1 USB adapter). Thread-safe."""

    def __init__(self, port, baud: int = 1_000_000, timeout: float = 0.02, name: str = ""):
        if isinstance(port, str):
            import serial  # pyserial
            self.ser = serial.Serial(port, baud, timeout=timeout)
        else:
            self.ser = port  # an already-open serial-like object (MockSerial)
        self.name = name
        self.lock = threading.Lock()
        self.errors = 0

    # -- low level
    def _read_status(self, deadline: float) -> tuple[int, int, bytes]:
        """Read one status packet (FF FF ID LEN ERR PARAMS CHK), or raise StsError at the deadline."""
        hdr = b""
        while hdr[-2:] != b"\xff\xff":
            if time.monotonic() > deadline:
                raise StsError("timeout waiting for header")
            c = self.ser.read(1)
            if not c:
                if time.monotonic() > deadline:
                    raise StsError("timeout waiting for header")
                continue
            hdr = hdr[-1:] + c
        head = self.ser.read(3)
        if len(head) < 3:
            raise StsError("short header")
        sid, ln, err = head
        if ln < 2:
            raise StsError("bad length")
        rest = self.ser.read(ln - 1)
        if len(rest) < ln - 1:
            raise StsError("short packet")
        params, chk = rest[:-1], rest[-1]
        if checksum(head + params) != chk:
            raise StsError("bad checksum")
        return sid, err, params

    def _drain(self):
        """After a timeout the late reply may still be on its way: let it arrive and throw it away, so it is never
        read as the answer to the next command (seen on the real robot: set_zero replies after > 20 ms)."""
        time.sleep(0.004)
        self.ser.reset_input_buffer()

    def _txrx(self, sid, instr, params=b"", expect=True, timeout: float = 0.03):
        with self.lock:
            self.ser.reset_input_buffer()
            self.ser.write(packet(sid, instr, params))
            if not expect or sid == BROADCAST:
                return None
            deadline = time.monotonic() + timeout
            while True:
                try:
                    rsid, err, data = self._read_status(deadline)
                except StsError:
                    self.errors += 1
                    self._drain()
                    raise
                if rsid == sid:
                    return err, data
                # a stray late reply from another servo: skip it and keep waiting for ours

    # -- API
    def ping(self, sid: int) -> bool:
        try:
            self._txrx(sid, PING)
            return True
        except StsError:
            return False

    def read(self, sid: int, addr: int, n: int) -> bytes:
        err, data = self._txrx(sid, READ, bytes([addr, n]))
        return data

    def write(self, sid: int, addr: int, data: bytes, timeout: float = 0.03) -> None:
        self._txrx(sid, WRITE, bytes([addr]) + data, timeout=timeout)

    def read_reg(self, sid: int, addr: int) -> int:
        name, size, _, _, sb, _ = REGISTERS[addr]
        return decode(int.from_bytes(self.read(sid, addr, size), "little"), size, sb)

    def write_reg(self, sid: int, addr: int, value: int) -> None:
        name, size, access, area, sb, _ = REGISTERS[addr]
        if "W" not in access:
            raise ValueError(f"register {name} is read-only")
        data = encode(value, size, sb)
        if area == "EEPROM":
            self.write(sid, 55, b"\x00")  # unlock
            if addr == 5:  # ID change: the reply may come from either ID, so don't wait for it
                self._txrx(sid, WRITE, bytes([addr]) + data, expect=False)
                time.sleep(0.05)
                self.write(value, 55, b"\x01")  # re-lock at the new ID
                return
            try:
                self.write(sid, addr, data, timeout=0.15)  # EEPROM writes reply late
            finally:
                self.write(sid, 55, b"\x01")  # re-lock
        else:
            self.write(sid, addr, data)

    def sync_read(self, ids, addr: int, n: int, chunk: int = 8) -> dict[int, bytes | None]:
        """Read n bytes at addr from many servos. Asked in chunks: on the real bus (FE-URT + 17 STS3215 at 1 Mbaud,
        measured 2026-12-20) one 17-servo request lost the last replies in 30-70% of reads, chunks of <= 14 never."""
        out = {}
        ids = list(ids)
        for k in range(0, len(ids), chunk):
            out.update(self._sync_read_one(ids[k:k + chunk], addr, n))
        return {i: out.get(i) for i in ids}

    def _sync_read_one(self, ids, addr, n):
        out = {}
        if not ids:
            return out
        want = set(ids)
        with self.lock:
            self.ser.reset_input_buffer()
            self.ser.write(packet(BROADCAST, SYNC_READ, bytes([addr, n]) + bytes(ids)))
            # replies take ~0.25 ms each at 1 Mbaud; a missing servo leaves a gap, not a stop
            deadline = time.monotonic() + 0.02 + 0.002 * len(ids)
            while want:
                try:
                    sid, err, data = self._read_status(deadline)
                except StsError as e:
                    self.errors += len(want)
                    if "timeout" not in str(e):
                        self._drain()
                    break
                if sid in want and len(data) == n:  # anything else is a stray late reply: ignore it
                    out[sid] = data
                    want.discard(sid)
        return out

    def sync_write(self, addr: int, per_id: dict[int, bytes]) -> None:
        if not per_id:
            return
        n = len(next(iter(per_id.values())))
        params = bytes([addr, n]) + b"".join(bytes([i]) + d for i, d in per_id.items())
        with self.lock:
            self.ser.write(packet(BROADCAST, SYNC_WRITE, params))


# ------------------------------------------------------------------------------------------------ mock hardware
class _MockServo:
    def __init__(self, sid):
        self.mem = bytearray(256)
        self.mem[0:2] = b"\x03\x0a"; self.mem[3:5] = b"\x09\x03"
        self.mem[5] = sid; self.mem[6] = 0; self.mem[8] = 1
        self.mem[11:13] = (4095).to_bytes(2, "little"); self.mem[13] = 70; self.mem[14] = 140; self.mem[15] = 40
        self.mem[16:18] = (1000).to_bytes(2, "little"); self.mem[21] = 32; self.mem[22] = 32; self.mem[33] = 0
        self.mem[48:50] = (1000).to_bytes(2, "little"); self.mem[55] = 1
        self.pos = 2048.0 + random.uniform(-40, 40)
        self.mem[42:44] = int(self.pos).to_bytes(2, "little")
        self.temp = 28.0 + random.uniform(0, 4)
        self.vel = 0.0
        self.t = time.monotonic()

    def u16(self, a): return int.from_bytes(self.mem[a:a + 2], "little")

    def step(self):
        now = time.monotonic(); dt = min(now - self.t, 0.1); self.t = now
        goal = decode(self.u16(42), 2, 15)
        torque = self.mem[40] == 1
        vmax = self.u16(46) or 3400  # ~5.2 rad/s
        if torque:
            err = goal - self.pos
            v = max(-vmax, min(vmax, err * 12.0))
            self.vel = v
            self.pos += v * dt
        else:
            self.vel = 0.0
        load = (min(1000, abs(goal - self.pos) * 4) * (1 if goal >= self.pos else -1)) if torque else 0
        load += random.uniform(-15, 15) if torque else 0
        self.temp += dt * (abs(load) / 1000 * 0.8 - (self.temp - 30) * 0.01)
        cur = abs(load) * 0.25 + (8 if torque else 2) + random.uniform(0, 3)
        self.mem[56:58] = encode(int(round(self.pos)) % 4096, 2, 15)
        self.mem[58:60] = encode(int(self.vel), 2, 15)
        self.mem[60:62] = encode(int(load), 2, 10)
        self.mem[62] = 120 + random.randint(-1, 1)
        self.mem[63] = int(self.temp)
        self.mem[65] = 0
        self.mem[66] = 1 if abs(self.vel) > 5 else 0
        self.mem[69:71] = encode(int(cur), 2, 15)

    def write(self, addr, data):
        if addr == 40 and data[0] == 128:  # calibration: present -> 2048
            off = decode(self.u16(31), 2, 11) + int(self.pos) - 2048
            self.mem[31:33] = encode(off, 2, 11)
            self.pos = 2048.0
            self.mem[42:44] = (2048).to_bytes(2, "little")
            return
        if addr < 40 and self.mem[55] == 1:
            return  # EEPROM locked: silently ignored like the real servo
        self.mem[addr:addr + len(data)] = data
        if addr <= 42 < addr + len(data) and self.mem[40] == 0:
            pass


class MockSerial:
    """Byte-level emulation of a bus of STS3215s (pyserial-like: write/read/reset_input_buffer)."""

    def __init__(self, ids):
        self.servos = {i: _MockServo(i) for i in ids}
        self.buf = bytearray()
        self.late = b""  # tests: bytes that arrive just after the next request (a late reply from an earlier one)

    def reset_input_buffer(self):
        self.buf.clear()

    def read(self, n):
        out = bytes(self.buf[:n]); del self.buf[:n]
        return out

    def _reply(self, sid, params=b""):
        body = bytes([sid, len(params) + 2, 0]) + params
        self.buf += b"\xff\xff" + body + bytes([checksum(body)])

    def write(self, pkt: bytes):
        self.buf += self.late; self.late = b""
        sid, ln, instr = pkt[2], pkt[3], pkt[4]
        p = pkt[5:5 + ln - 2]
        if checksum(pkt[2:5 + ln - 2]) != pkt[5 + ln - 2]:
            return
        for s in self.servos.values():
            s.step()
        if instr == PING and sid in self.servos:
            self._reply(sid)
        elif instr == READ and sid in self.servos:
            self._reply(sid, bytes(self.servos[sid].mem[p[0]:p[0] + p[1]]))
        elif instr == WRITE and sid in self.servos:
            self.servos[sid].write(p[0], p[1:])
            new = self.servos[sid].mem[5]
            if new != sid:  # ID changed
                self.servos[new] = self.servos.pop(sid)
            self._reply(new)
        elif instr == SYNC_READ:
            addr, n = p[0], p[1]
            for i in p[2:]:
                if i in self.servos:
                    self._reply(i, bytes(self.servos[i].mem[addr:addr + n]))
        elif instr == SYNC_WRITE:
            addr, n = p[0], p[1]
            rec = p[2:]
            for k in range(0, len(rec), n + 1):
                i = rec[k]
                if i in self.servos:
                    self.servos[i].write(addr, rec[k + 1:k + 1 + n])
        return len(pkt)


def ticks_to_rad(ticks: float, zero: float, sign: int) -> float:
    return sign * (ticks - zero) * 2 * math.pi / TICKS_PER_REV


def rad_to_ticks(q: float, zero: float, sign: int) -> int:
    return int(round(zero + sign * q * TICKS_PER_REV / (2 * math.pi)))
