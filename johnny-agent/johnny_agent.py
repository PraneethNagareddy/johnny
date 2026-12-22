#!/usr/bin/env python3
"""johnny-agent — runs ON the Raspberry Pi. Owns the servo buses + sensors and speaks one JSON protocol over
  * WebSocket  ws://<pi>:8765   (WiFi, default)
  * UART       newline-delimited JSON on /dev/serial0 (dock fallback)

Run on the Pi:   python3 johnny_agent.py                (real hardware, config: robot_config.json)
Run on the Mac:  python3 johnny_agent.py --mock         (18 simulated STS3215 + INA226 + IMU)

Protocol (every client message may carry "rid"; the reply echoes it):
  -> {"cmd": "...", "rid": 7, ...}            <- {"type": "reply", "rid": 7, "ok": true, "result": ...}
  <- {"type": "hello", ...}  on connect       <- {"type": "telemetry", ...} at telemetry_hz
  <- {"type": "event", "event": "gesture_started|gesture_done|gesture_stopped|log", ...}
Commands: ping, get_config, torque, set_position, set_joints, read_reg, read_all_regs, write_reg, set_zero,
          update_joint, play_gesture, stop, scan
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import sts
from sensors import INA226, ICM45686, MockINA226, MockIMU, Unavailable

log = logging.getLogger("johnny")
HERE = Path(__file__).resolve().parent


def min_jerk(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * u * (10 - 15 * u + 6 * u * u)


def lead_in_time(g: dict, start_q: dict, speed: float = 1.0) -> float:
    """Time to move from the current pose to the first keyframe: at least g['lead_in'], and slow enough that the
    min-jerk peak speed (1.875 * delta / T) stays under `speed` rad/s. Same rule in studio/physics.py and main.js."""
    kfs = sorted(g["keyframes"], key=lambda k: k["t"])
    first = kfs[0]["q"] if kfs else {}
    delta = max([abs(v - start_q.get(n, 0.0)) for n, v in first.items()] or [0.0])
    return max(float(g.get("lead_in", 1.0)), 1.875 * delta / max(0.1, speed) - float(kfs[0]["t"] if kfs else 0))


_T0 = time.monotonic()


def system_stats() -> dict:
    """Pi health for wireless debugging: CPU temperature, WiFi link (from /proc/net/wireless), load, uptime."""
    out = dict(uptime_s=round(time.monotonic() - _T0))
    try:
        out["cpu_temp_c"] = round(int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000, 1)
    except Exception:
        pass
    try:
        for line in Path("/proc/net/wireless").read_text().splitlines()[2:]:
            f = line.split()
            out.update(wifi_iface=f[0].rstrip(":"), wifi_dbm=float(f[3].rstrip(".")))
            break
    except Exception:
        pass
    try:
        out["load1"] = round(os.getloadavg()[0], 2)
    except Exception:
        pass
    return out


ANGLE_KEYS = ("min_deg", "max_deg", "startup_deg", "rest_deg")


def remap_angles(j: dict, new_zero: float, new_sign: int, keep=()):
    """Re-express a joint's saved angles (limits, startup, rest) for a new zero/sign so each still points at the
    same physical servo position. `keep`: keys the caller just set in the new frame (left as they are)."""
    for k in ANGLE_KEYS:
        if k in keep or j.get(k) is None:
            continue
        ticks = sts.rad_to_ticks(math.radians(j[k]), j["zero_ticks"], j["sign"])
        j[k] = round(math.degrees(sts.ticks_to_rad(ticks, new_zero, new_sign)), 2)
    if j["min_deg"] > j["max_deg"]:  # a sign flip mirrors the range
        j["min_deg"], j["max_deg"] = j["max_deg"], j["min_deg"]


def _safe(read):
    """A sensor read error (an I2C glitch, e.g. while USB devices are plugged in) must not drop the whole frame."""
    try:
        return read()
    except Exception as e:
        return dict(ok=False, error=f"{type(e).__name__}: {e}")


class Robot:
    def __init__(self, cfg_path: Path, mock: bool):
        self.cfg_path = cfg_path
        self.cfg = json.loads(cfg_path.read_text())
        self.mock = mock
        self.joints = {j["name"]: j for j in self.cfg["joints"]}
        self.by_id = {j["id"]: j for j in self.cfg["joints"]}
        self.buses: dict[str, sts.StsBus] = {}
        self._bus_retry: dict[str, float] = {}
        for bname in self.cfg["buses"]:
            self._open_bus(bname)
        self.miss: dict[int, int] = {}       # consecutive telemetry misses per servo
        self.last_try: dict[int, float] = {}
        self.last_servo: dict[int, dict] = {}
        if mock:
            self.ina = MockINA226(lambda: sum(abs(s.get("current_ma", 0)) for s in self.last_servo.values()) / 1000)
            self.imu = MockIMU()
        else:
            try:
                c = self.cfg["ina226"]; self.ina = INA226(c["i2c_bus"], c["address"], c["shunt_ohm"])
            except Exception as e:
                self.ina = Unavailable(f"INA226: {e}")
            try:
                c = self.cfg["imu"]
                self.imu = ICM45686(c["i2c_bus"], c["address"], mount_rpy_deg=c.get("mount_rpy_deg", (0, 0, 0)))
            except Exception as e:
                self.imu = Unavailable(f"ICM-45686: {e}")
        self.pending_events: list[dict] = []
        self.gesture_task: asyncio.Task | None = None
        self.gesture_state = None

    def _open_bus(self, bname):
        """Open (or re-open) one servo bus. Called at start and from telemetry every 2 s while it is missing, so an
        adapter plugged in after boot, or unplugged and back, is picked up without restarting the agent."""
        b = self.cfg["buses"][bname]
        self._bus_retry[bname] = time.monotonic()
        try:
            ids = [j["id"] for j in self.cfg["joints"] if j["bus"] == bname]
            port = sts.MockSerial(ids) if self.mock else b["port"]
            self.buses[bname] = sts.StsBus(port, b.get("baud", 1_000_000), name=bname)
            log.info("bus %s open: %s", bname, b.get("port"))
        except Exception as e:
            if not getattr(self, "_bus_logged", {}).get(bname):
                log.error("bus %s (%s) unavailable: %s (retrying every 2 s)", bname, b.get("port"), e)
            self.__dict__.setdefault("_bus_logged", {})[bname] = True

    def _drop_bus(self, bname, e):
        log.error("bus %s lost: %s (will reopen)", bname, e)
        bus = self.buses.pop(bname, None)
        self.__dict__.setdefault("_bus_logged", {})[bname] = False
        try:
            bus.ser.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ helpers
    def bus_of(self, sid: int) -> sts.StsBus:
        j = self.by_id.get(sid)
        if j and j["bus"] in self.buses:
            return self.buses[j["bus"]]
        if len(self.buses) == 1:
            return next(iter(self.buses.values()))
        raise KeyError(f"servo {sid} is not in robot_config.json (add it, or pass 'bus')")

    def clamp_q(self, j, q):
        return max(math.radians(j["min_deg"]), min(math.radians(j["max_deg"]), q))

    def q_to_ticks(self, j, q):
        # clamp to the joint limits, then to the servo's single-turn travel (0..4095) so nothing is ever sent
        # as a negative / multi-turn goal
        return max(0, min(4095, sts.rad_to_ticks(self.clamp_q(j, q), j["zero_ticks"], j["sign"])))

    def save_cfg(self):
        tmp = self.cfg_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cfg, indent=1)); os.replace(tmp, self.cfg_path)

    # ------------------------------------------------------------------ telemetry (blocking, run in a thread)
    def read_telemetry(self) -> dict:
        servos = []
        now = time.monotonic()
        for bname in self.cfg["buses"]:
            if bname not in self.buses and now - self._bus_retry.get(bname, 0) > 2.0:
                self._open_bus(bname)
        for bname, bus in list(self.buses.items()):
            all_ids = [j["id"] for j in self.cfg["joints"] if j["bus"] == bname]
            # a servo that stopped answering costs a timeout in every read: poll it only once a second
            ids = [i for i in all_ids if self.miss.get(i, 0) < 5 or now - self.last_try.get(i, 0) > 1.0]
            for i in ids:
                self.last_try[i] = now
            try:
                fast = bus.sync_read(ids, 56, 15)
                ctrl = bus.sync_read(ids, 40, 4)
            except Exception as e:  # adapter unplugged (SerialException / OSError)
                self._drop_bus(bname, e)
                servos += [dict(id=i, joint=self.by_id[i]["name"], ok=False, error=f"bus {bname} lost") for i in all_ids]
                continue
            for sid in all_ids:
                j = self.by_id[sid]
                if sid not in ids:
                    servos.append(dict(id=sid, joint=j["name"], ok=False, error="not responding")); continue
                f, c = fast.get(sid), ctrl.get(sid)
                if f is not None and len(f) != 15:
                    f = None
                if f is None:
                    self.miss[sid] = self.miss.get(sid, 0) + 1
                    servos.append(dict(id=sid, joint=j["name"], ok=False,
                                       **({"error": "not responding"} if self.miss[sid] >= 5 else {}))); continue
                self.miss[sid] = 0
                u = lambda a, n=2, sb=None: sts.decode(int.from_bytes(f[a - 56:a - 56 + n], "little"), n, sb)
                pos = u(56, 2, 15)
                s = dict(id=sid, joint=j["name"], ok=True, ticks=pos,
                         q=round(sts.ticks_to_rad(pos, j["zero_ticks"], j["sign"]), 4),
                         speed=round(u(58, 2, 15) * 2 * math.pi / 4096 * j["sign"], 3),
                         load=u(60, 2, 10) / 10.0, voltage=f[62 - 56] / 10.0, temp=f[63 - 56],
                         status=f[65 - 56], moving=f[66 - 56], current_ma=round(u(69, 2, 15) * 6.5, 1))
                if c is not None:
                    goal = sts.decode(int.from_bytes(c[2:4], "little"), 2, 15)
                    s.update(torque=c[0], goal_ticks=goal, q_goal=round(sts.ticks_to_rad(goal, j["zero_ticks"], j["sign"]), 4))
                self.last_servo[sid] = s
                servos.append(s)
        for j in self.cfg["joints"]:
            if j["bus"] not in self.buses:
                servos.append(dict(id=j["id"], joint=j["name"], ok=False, error=f"bus {j['bus']} missing"))
        self._check_temps(servos)
        return dict(type="telemetry", t=time.time(), servos=servos, power=_safe(self.ina.read), imu=_safe(self.imu.read),
                    gesture=self.gesture_state, bus_errors={k: b.errors for k, b in self.buses.items()},
                    system=self._system())

    def _system(self):
        now = time.monotonic()  # refreshed once a second, it reads a few /proc files
        if now - getattr(self, "_sys_t", 0) > 1.0:
            self._sys_t, self._sys = now, system_stats()
        return self._sys

    def _check_temps(self, servos):
        """Warn once per crossing when a servo passes safety.warn_temp_c (default 60 C). The STS3215 itself
        cuts torque at its max_temperature register (70 C default)."""
        lim = self.cfg.get("safety", {}).get("warn_temp_c", 60)
        hot = {s["id"] for s in servos if s.get("ok") and s["temp"] >= lim}
        for sid in hot - getattr(self, "_hot", set()):
            self.pending_events.append(dict(type="event", event="overtemp", id=sid, joint=self.by_id[sid]["name"],
                                            temp=self.last_servo[sid]["temp"], limit=lim))
        self._hot = hot

    # ------------------------------------------------------------------ commands (blocking parts in threads)
    def torque(self, ids, on: bool):
        ids = [j["id"] for j in self.cfg["joints"]] if ids == "all" else ids
        for bname, bus in self.buses.items():
            mine = {i: bytes([1 if on else 0]) for i in ids if self.by_id.get(i, {}).get("bus") == bname}
            bus.sync_write(40, mine)
        return {"ids": ids, "on": on}

    def set_position(self, sid, ticks=None, rad=None, deg=None, speed=0, acc=0, enable_torque=True):
        j = self.by_id.get(sid)
        if ticks is None:
            if j is None:
                raise ValueError("rad/deg need the servo in robot_config.json; send raw 'ticks' instead")
            q = math.radians(deg) if deg is not None else rad
            ticks = self.q_to_ticks(j, q)
        ticks = int(max(0, min(4095, ticks)))
        bus = self.bus_of(sid)
        data = bytes([int(acc)]) + sts.encode(ticks, 2, 15) + b"\x00\x00" + int(speed).to_bytes(2, "little")
        bus.write(sid, 41, data)
        if enable_torque:
            bus.write(sid, 40, b"\x01")
        return {"id": sid, "goal_ticks": ticks}

    def write_targets(self, q: dict[str, float], torque_on=False):
        # acc (41), goal position (42), goal time (44), goal speed (46) together, acc = speed = 0 (= unlimited):
        # a speed/acc left in a servo's RAM by set_position (the servo panel's Go) would otherwise cap that one
        # servo and it lags the trajectory (seen: right arm-pitch at speed 600 in wave_both)
        for bname, bus in self.buses.items():
            per = {j["id"]: b"\x00" + sts.encode(self.q_to_ticks(j, v), 2, 15) + b"\x00\x00\x00\x00"
                   for n, v in q.items() if (j := self.joints.get(n)) and j["bus"] == bname}
            if torque_on:
                bus.sync_write(40, {i: b"\x01" for i in per})
            bus.sync_write(41, per)

    def read_all_regs(self, sid):
        bus = self.bus_of(sid)
        raw = bus.read(sid, 0, 40) + bus.read(sid, 40, 31)  # EEPROM block, then SRAM block
        out = {}
        for a, (name, size, acc, area, sb, desc) in sts.REGISTERS.items():
            out[a] = sts.decode(int.from_bytes(raw[a:a + size], "little"), size, sb)
        return out

    def set_zero(self, sid, method="servo"):
        """The servo's current position is the joint's SQUARE pose (strict 0/90 deg, servo horn square), which is
        q = square_deg in MJCF coordinates, not q = 0: the MJCF's q = 0 is the tuned balance pose with the legs
        slightly bent (e1: hip-pitch +5, knee -30, ankle-pitch +25 deg from square)."""
        j = self.by_id[sid]
        bus = self.bus_of(sid)
        present = bus.read_reg(sid, 56)
        sq = math.radians(j.get("square_deg", 0.0))
        # q = square_deg at `present` -> zero ticks (MJCF q = 0) in the current raw frame
        new_zero = sts.rad_to_ticks(-sq, present, j["sign"])
        # startup/rest poses stay on the same physical positions. Limits do NOT: they are MJCF joint angles and
        # marking the square pose is what puts the servo into the MJCF frame (the old agent shifted them by the
        # servo's pre-calibration offset, up to 109 deg).
        remap_angles(j, new_zero, j["sign"], keep=("min_deg", "max_deg"))
        if method == "servo":
            # STS calibration: torque register = 128 -> the servo stores an offset so present position reads 2048
            bus.write(sid, 40, bytes([128]), timeout=0.15)  # stores an EEPROM offset: replies late
            time.sleep(0.1)
            j["zero_ticks"] = sts.rad_to_ticks(-sq, 2048, j["sign"])
        else:  # software: remember where MJCF q = 0 is, in raw ticks, in robot_config.json
            j["zero_ticks"] = new_zero
        self.save_cfg()
        return {"id": sid, "method": method, "zero_ticks": j["zero_ticks"], "square_deg": j.get("square_deg", 0.0),
                "present": bus.read_reg(sid, 56)}

    def update_joint(self, name, fields):
        """Settings tab save. `fields`: only what the user changed."""
        j = self.joints[name]
        f = dict(fields)
        if "sign" in f and "zero_ticks" not in f and f["sign"] != j["sign"]:
            # a direction flip pivots about the marked SQUARE pose, not about MJCF q = 0: the position you marked as
            # square must still read square_deg (else e.g. a straight knee reads +30 instead of -30 deg)
            sq_t = math.radians(f.get("square_deg", j.get("square_deg", 0.0))) * sts.TICKS_PER_REV / (2 * math.pi)
            f["zero_ticks"] = int(round(j["zero_ticks"] + j["sign"] * sq_t - f["sign"] * sq_t))
        if "zero_ticks" in f or "sign" in f:  # angles not sent now keep pointing at the same physical position
            remap_angles(j, f.get("zero_ticks", j["zero_ticks"]), f.get("sign", j["sign"]), keep=fields.keys())
        for k in ("id", "bus", "sign", "zero_ticks", "min_deg", "max_deg", "startup_deg", "rest_deg", "square_deg"):
            if k in f:
                j[k] = f[k]
        if j["min_deg"] > j["max_deg"]:
            raise ValueError(f"min {j['min_deg']} is above max {j['max_deg']}")
        self.by_id = {jj["id"]: jj for jj in self.cfg["joints"]}
        self.save_cfg()
        return j

    def wiggle(self, sid, amp_ticks=50, times=2):
        """Move servo `sid` about +-4 degrees around where it is, twice, then back, so you can see which joint it is.
        Works for any ID (raw ticks, no joint config needed). Torque is restored to what it was."""
        bus = self.bus_of(sid)
        was_on = bus.read_reg(sid, 40) == 1
        p = bus.read_reg(sid, 56)
        try:
            for tgt in [p + amp_ticks, p - amp_ticks] * times + [p]:
                self.set_position(sid, ticks=max(0, min(4095, tgt)), speed=500, acc=40)
                time.sleep(0.3)
        finally:
            if not was_on:
                time.sleep(0.2)
                bus.write(sid, 40, b"\x00")
        return {"id": sid, "present": p}

    def scan(self, bus_name):
        bus = self.buses[bus_name]
        before = bus.errors
        try:
            return [i for i in range(0, 254) if bus.ping(i)]
        finally:
            bus.errors = before  # missing IDs time out by design; don't count them as bus errors

    def current_q(self):
        return {s["joint"]: s["q"] for s in self.last_servo.values() if s.get("ok")}

    # ------------------------------------------------------------------ gesture player (runs on the Pi)
    async def play_gesture(self, g: dict, emit):
        if self.gesture_task and not self.gesture_task.done():
            self.gesture_task.cancel()
        self.gesture_task = asyncio.create_task(self._play(g, emit))
        return {"name": g.get("name"), "keyframes": len(g.get("keyframes", []))}

    async def _play(self, g, emit):
        hz = 50
        kfs = sorted(g["keyframes"], key=lambda k: k["t"])
        start_q = self.current_q()
        lead = lead_in_time(g, start_q, self.cfg.get("safety", {}).get("lead_in_speed", 1.0))
        names = [n for n in self.joints if any(n in k["q"] for k in kfs)]
        # timeline: current pose at 0, then keyframes shifted by the lead-in; missing joints hold their last value
        times, poses, last = [0.0], [dict(start_q)], dict(start_q)
        for k in kfs:
            last = {**last, **k["q"]}
            times.append(lead + float(k["t"])); poses.append(dict(last))
        total = times[-1]
        loops = int(g.get("loops", 1))
        await asyncio.to_thread(self.torque, [self.joints[n]["id"] for n in names], True)
        await emit(dict(type="event", event="gesture_started", name=g.get("name"), duration=total))
        try:
            for loop in range(loops):
                t0 = time.monotonic()
                while True:
                    t = time.monotonic() - t0
                    if t > total:
                        break
                    i = max(0, min(len(times) - 2, next((k for k in range(len(times) - 1) if t < times[k + 1]), len(times) - 2)))
                    u = min_jerk((t - times[i]) / max(1e-6, times[i + 1] - times[i]))
                    q = {n: poses[i].get(n, poses[i + 1].get(n, 0.0)) * (1 - u) + poses[i + 1].get(n, poses[i].get(n, 0.0)) * u
                         for n in names}
                    self.gesture_state = dict(name=g.get("name"), t=round(t, 3), duration=total, loop=loop)
                    await asyncio.to_thread(self.write_targets, q)
                    await asyncio.sleep(max(0.0, 1 / hz - (time.monotonic() - t0 - t)))
                if loops > 1:
                    times[0], poses[0] = 0.0, dict(poses[-1])
            await emit(dict(type="event", event="gesture_done", name=g.get("name")))
        except asyncio.CancelledError:
            await emit(dict(type="event", event="gesture_stopped", name=g.get("name")))
            raise
        finally:
            self.gesture_state = None

    def stop(self):
        if self.gesture_task and not self.gesture_task.done():
            self.gesture_task.cancel()
        # hold where we are
        q = self.current_q()
        self.write_targets(q)
        return {"held": len(q)}


class Agent:
    def __init__(self, robot: Robot):
        self.robot = robot
        self.clients: set = set()  # objects with async send(str) and .hz

    def hello(self):
        return dict(type="hello", agent="johnny-agent", version=1, mock=self.robot.mock, host=socket.gethostname(),
                    config=self.robot.cfg, registers={a: dict(name=r[0], size=r[1], access=r[2], area=r[3],
                                                              signed=r[4] is not None, desc=r[5])
                                                      for a, r in sts.REGISTERS.items()},
                    status_bits=sts.STATUS_BITS)

    async def emit(self, msg):
        data = json.dumps(msg)
        for c in list(self.clients):
            try:
                await c.send(data)
            except Exception:
                self.clients.discard(c)

    async def handle(self, msg: dict):
        r = self.robot
        cmd = msg.get("cmd")
        th = asyncio.to_thread
        if cmd == "ping":
            return {"pong": time.time(), "mock": r.mock}
        if cmd == "get_config":
            return r.cfg
        if cmd == "torque":
            return await th(r.torque, msg.get("ids", "all"), bool(msg["on"]))
        if cmd == "set_position":
            return await th(r.set_position, int(msg["id"]), msg.get("ticks"), msg.get("rad"), msg.get("deg"),
                            msg.get("speed", 0), msg.get("acc", 0), msg.get("enable_torque", True))
        if cmd == "set_joints":
            await th(r.write_targets, msg["q"], bool(msg.get("torque_on", True)))
            return {"n": len(msg["q"])}
        if cmd == "read_reg":
            sid = int(msg["id"]); return {"addr": msg["addr"], "value": await th(r.bus_of(sid).read_reg, sid, int(msg["addr"]))}
        if cmd == "read_all_regs":
            return await th(r.read_all_regs, int(msg["id"]))
        if cmd == "write_reg":
            sid = int(msg["id"]); await th(r.bus_of(sid).write_reg, sid, int(msg["addr"]), int(msg["value"]))
            return {"written": True}
        if cmd == "set_zero":
            return await th(r.set_zero, int(msg["id"]), msg.get("method", "servo"))
        if cmd == "update_joint":
            return r.update_joint(msg["name"], msg.get("fields", {}))
        if cmd == "play_gesture":
            return await r.play_gesture(msg["gesture"], self.emit)
        if cmd == "stop":
            return await th(r.stop)
        if cmd == "scan":
            return {b: await th(r.scan, b) for b in ([msg["bus"]] if msg.get("bus") else r.buses)}
        if cmd == "wiggle":
            return await th(r.wiggle, int(msg["id"]))
        if cmd == "go_pose":
            # startup / rest pose: every joint that has one moves there smoothly (peak <= lead_in_speed); others hold
            key = {"startup": "startup_deg", "rest": "rest_deg"}[msg["pose"]]
            q = {j["name"]: math.radians(j[key]) for j in r.cfg["joints"] if j.get(key) is not None}
            if not q:
                raise ValueError(f"no joint has a {msg['pose']} position yet (servo → Settings)")
            g = dict(name=f"{msg['pose']} pose", lead_in=1.5, loops=1, keyframes=[{"t": 0.0, "q": q}])
            return await r.play_gesture(g, self.emit)
        if cmd == "power":
            return await self.power(msg.get("action"))
        raise ValueError(f"unknown cmd {cmd!r}")

    async def power(self, action):
        """Shut down / reboot the Pi cleanly (so the SD card is never cut mid-write). Stops any gesture first; torque
        is left as it is, so a standing Johnny keeps holding until its power is switched off."""
        if action not in ("shutdown", "reboot"):
            raise ValueError("action must be 'shutdown' or 'reboot'")
        if self.robot.mock or not sys.platform.startswith("linux"):
            raise RuntimeError("refused: this is not the robot (mock agent / not a Pi)")
        argv = ["sudo", "-n", "/usr/bin/systemctl", "poweroff" if action == "shutdown" else "reboot"]
        if subprocess.run(["sudo", "-n", "-l", *argv[2:]], capture_output=True).returncode != 0:
            raise RuntimeError("no permission: run install_pi.sh again (it allows the agent to power off the Pi)")
        if self.robot.gesture_task and not self.robot.gesture_task.done():
            await asyncio.to_thread(self.robot.stop)
        log.warning("%s requested by the studio", action)
        await self.emit(dict(type="event", event="power", action=action))
        asyncio.get_running_loop().call_later(1.0, lambda: subprocess.Popen(argv))
        return {"action": action, "in_s": 1.0}

    async def on_message(self, client, text: str):
        try:
            msg = json.loads(text)
        except json.JSONDecodeError:
            return
        rid = msg.get("rid")
        try:
            res = await self.handle(msg)
            reply = dict(type="reply", rid=rid, ok=True, result=res)
        except Exception as e:
            log.warning("cmd %s failed: %s", msg.get("cmd"), e)
            reply = dict(type="reply", rid=rid, ok=False, error=f"{type(e).__name__}: {e}")
        try:
            await client.send(json.dumps(reply))
        except Exception:
            pass

    async def telemetry_loop(self, hz: float):
        n = 0
        while True:
            t0 = time.monotonic()
            try:
                tel = await asyncio.to_thread(self.robot.read_telemetry)
                while self.robot.pending_events:
                    await self.emit(self.robot.pending_events.pop(0))
                data = json.dumps(tel)
                for c in list(self.clients):
                    if n % max(1, round(hz / c.hz)) == 0:
                        try:
                            await c.send(data)
                        except Exception:
                            self.clients.discard(c)
            except Exception as e:
                log.exception("telemetry: %s", e)
            n += 1
            await asyncio.sleep(max(0.0, 1 / hz - (time.monotonic() - t0)))


class WsClient:
    def __init__(self, ws, hz):
        self.ws, self.hz = ws, hz

    async def send(self, s):
        await self.ws.send(s)


class UartClient:
    """Newline-delimited JSON over the Pi UART (dock). Reader runs in a thread."""

    def __init__(self, port, baud, hz, agent: Agent, loop):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.5)
        self.hz, self.agent, self.loop = hz, agent, loop
        self.wlock = threading.Lock()
        self.busy_until = 0.0
        threading.Thread(target=self._reader, daemon=True).start()

    async def send(self, s):
        # Telemetry adapts to the line rate (a 4.7 KB frame needs ~50 ms at 921600 baud, ~0.4 s at 115200):
        # a frame is dropped if the previous one can't have left the wire yet (x1.3 margin). Replies/events always go.
        if s.startswith('{"type": "telemetry"'):
            now = time.monotonic()
            if now < self.busy_until:
                return
            self.busy_until = now + len(s) * 10 / self.ser.baudrate * 1.3
        await asyncio.to_thread(self._write, s)

    def _write(self, s):
        with self.wlock:
            self.ser.write(s.encode() + b"\n")

    def _reader(self):
        buf = b""
        while True:
            buf += self.ser.read(self.ser.in_waiting or 1)
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if line == b'{"cmd":"hello"}':
                    asyncio.run_coroutine_threadsafe(self.send(json.dumps(self.agent.hello())), self.loop)
                elif line:
                    asyncio.run_coroutine_threadsafe(self.agent.on_message(self, line.decode(errors="replace")), self.loop)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "robot_config.json"))
    ap.add_argument("--mock", action="store_true", help="simulated servos + sensors (no hardware)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int)
    ap.add_argument("--uart", help="also serve on this serial port (dock), e.g. /dev/serial0")
    ap.add_argument("--no-uart", action="store_true")
    ap.add_argument("--no-ble", action="store_true", help="no Bluetooth Wi-Fi setup service")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import websockets

    robot = Robot(Path(a.config), a.mock)
    agent = Agent(robot)
    cfg = robot.cfg
    port = a.port or cfg["server"]["ws_port"]
    hz = cfg["server"]["telemetry_hz"]

    async def ws_handler(ws):
        c = WsClient(ws, hz)
        await ws.send(json.dumps(agent.hello()))
        agent.clients.add(c)
        log.info("client connected: %s", ws.remote_address)
        try:
            async for text in ws:
                await agent.on_message(c, text)
        finally:
            agent.clients.discard(c)
            log.info("client left: %s", ws.remote_address)

    uart_port = a.uart or (None if (a.no_uart or a.mock) else cfg.get("uart", {}).get("port"))
    if uart_port and os.path.exists(uart_port):
        try:
            agent.clients.add(UartClient(uart_port, cfg["uart"]["baud"], cfg["uart"]["telemetry_hz"], agent,
                                         asyncio.get_running_loop()))
            log.info("UART link on %s", uart_port)
        except Exception as e:
            log.error("UART %s: %s", uart_port, e)

    ble_task = None
    if not a.mock and not a.no_ble:  # Wi-Fi setup over Bluetooth (ble_setup.py); logs and gives up without BlueZ
        import ble_setup
        ble_task = asyncio.create_task(ble_setup.BleSetup(cfg.get("ble_setup"), port).run())

    async with websockets.serve(ws_handler, a.host, port, max_size=8 * 2**20):
        log.info("johnny-agent %s on ws://%s:%d  (%d Hz telemetry)", "MOCK" if a.mock else "", a.host, port, hz)
        await agent.telemetry_loop(hz)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
