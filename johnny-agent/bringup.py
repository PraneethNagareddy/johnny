#!/usr/bin/env python3
"""First-power-up checklist, run ON the Pi (stop the service first so the ports are free):

    sudo systemctl stop johnny-agent@$USER
    .venv/bin/python bringup.py            # or --mock to see the output format on any machine

Checks: bus serial ports open, every configured servo answers on its bus (and no unexpected IDs), servo mode is
position (0), voltage 9-13 V, temperature, EEPROM angle limits not clipping the joint range, INA226 IDs
(manufacturer 0x5449 'TI', die 0x2260), ICM-45686 WHO_AM_I (0xE9) and |accel| ~ 1 g at rest.
"""
import argparse
import json
import math
import time
from pathlib import Path

import sts

HERE = Path(__file__).resolve().parent
results = []


def report(ok, what, detail=""):
    tag = {True: "PASS", False: "FAIL", None: "WARN"}[ok]
    results.append(ok)
    print(f"  {tag}  {what}" + (f"  — {detail}" if detail else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "robot_config.json"))
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--full-scan", action="store_true", help="ping IDs 0-253 on every bus (slow), to find strays")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())

    print("\n[servo buses]")
    for bname, b in cfg["buses"].items():
        joints = [j for j in cfg["joints"] if j["bus"] == bname]
        try:
            bus = sts.StsBus(sts.MockSerial([j["id"] for j in joints]) if a.mock else b["port"], b.get("baud", 1_000_000))
            report(True, f"bus {bname}: open {b['port']} @ {b.get('baud', 1_000_000)}")
        except Exception as e:
            report(False, f"bus {bname}: cannot open {b['port']}", str(e)); continue
        for j in joints:
            sid = j["id"]
            if not bus.ping(sid):
                report(False, f"  #{sid:<3} {j['name']}", "no reply (ID? wiring? bus?)"); continue
            try:
                mode = bus.read_reg(sid, 33); v = bus.read_reg(sid, 62) / 10; t = bus.read_reg(sid, 63)
                lo, hi = bus.read_reg(sid, 9), bus.read_reg(sid, 11); pos = bus.read_reg(sid, 56)
                fw = f"{bus.read_reg(sid, 0)}.{bus.read_reg(sid, 1)}"
                issues = []
                if mode != 0: issues.append(f"mode {mode} (needs 0 = position)")
                if not 9.0 <= v <= 13.0: issues.append(f"voltage {v} V")
                if t >= 60: issues.append(f"hot {t} °C")
                need_lo = sts.rad_to_ticks(math.radians(j["min_deg"]), j["zero_ticks"], j["sign"])
                need_hi = sts.rad_to_ticks(math.radians(j["max_deg"]), j["zero_ticks"], j["sign"])
                need_lo, need_hi = sorted((need_lo, need_hi))
                if need_lo < -1 or need_hi > 4096:  # +-180 deg maps to 0..4096: full travel, fine
                    issues.append(f"config range {j['min_deg']}..{j['max_deg']}° exceeds the servo travel around zero "
                                  f"{j['zero_ticks']} (ticks {need_lo}..{need_hi}); the agent clamps to 0..4095")
                need_lo, need_hi = max(0, need_lo), min(4095, need_hi)
                if (lo or hi) and (need_lo < lo or need_hi > hi):
                    issues.append(f"EEPROM angle limits {lo}..{hi} clip the joint range {need_lo}..{need_hi}")
                q = math.degrees(sts.ticks_to_rad(pos, j["zero_ticks"], j["sign"]))
                report(None if issues else True, f"  #{sid:<3} {j['name']:<18} fw {fw}  {v:4.1f} V  {t} °C  pos {pos} ({q:+.1f}°)",
                       "; ".join(issues))
            except sts.StsError as e:
                report(False, f"  #{sid:<3} {j['name']}", f"read failed: {e}")
        if a.full_scan:
            found = [i for i in range(254) if bus.ping(i)]
            stray = sorted(set(found) - {j["id"] for j in joints})
            report(not stray, f"bus {bname}: full scan found {found}", f"unexpected IDs {stray}" if stray else "")
        # throughput: one telemetry sync-read
        ids = [j["id"] for j in joints]
        t0 = time.perf_counter(); n = 20
        for _ in range(n):
            bus.sync_read(ids, 56, 15)
        ms = (time.perf_counter() - t0) / n * 1000
        report(ms < 15 if not a.mock else True, f"bus {bname}: sync-read of {len(ids)} servos takes {ms:.1f} ms",
               "" if ms < 15 else "slow: check USB latency / baud")

    print("\n[I2C sensors]")
    if a.mock:
        report(None, "INA226 / ICM-45686", "skipped in --mock")
    else:
        try:
            from smbus2 import SMBus
            c = cfg["ina226"]; i2c = SMBus(c["i2c_bus"])
            rd = lambda reg: (lambda b: (b[0] << 8) | b[1])(i2c.read_i2c_block_data(c["address"], reg, 2))
            man, die = rd(0xFE), rd(0xFF)
            report(man == 0x5449 and die == 0x2260, f"INA226 @0x{c['address']:02x}", f"manufacturer 0x{man:04x}, die 0x{die:04x}")
            v = rd(0x02) * 1.25e-3
            report(9.0 <= v <= 13.0, f"INA226 bus voltage {v:.2f} V")
        except Exception as e:
            report(False, "INA226", str(e))
        try:
            from smbus2 import SMBus
            c = cfg["imu"]; i2c = SMBus(c["i2c_bus"])
            who = i2c.read_byte_data(c["address"], 0x72)
            report(who == 0xE9, f"ICM-45686 @0x{c['address']:02x} WHO_AM_I 0x{who:02x}", "" if who == 0xE9 else "expected 0xE9 (address 0x68/0x69?)")
            from sensors import ICM45686
            imu = ICM45686(c["i2c_bus"], c["address"]); time.sleep(0.5)
            r = imu.read()
            if r.get("ok"):
                g = math.sqrt(sum(x * x for x in r["accel"]))
                report(abs(g - 9.81) < 0.8, f"ICM-45686 |accel| {g:.2f} m/s² at rest, byte order {'LE' if imu.little else 'BE'}",
                       f"roll {r['rpy_deg'][0]:.1f}° pitch {r['rpy_deg'][1]:.1f}°")
            else:
                report(False, "ICM-45686 read", r.get("error", ""))
        except Exception as e:
            report(False, "ICM-45686", str(e))

    bad, warn = results.count(False), results.count(None)
    print(f"\n{len(results) - bad - warn} pass, {warn} warn, {bad} fail\n")


if __name__ == "__main__":
    main()
