#!/usr/bin/env python3
"""Emergency torque-off for every servo on the bus (Pi side of tools/panic_button.py).

1. SIGINT to johnny-core / johnny-sysid / johnny-bus-bench (each turns torque off itself on exit).
2. After 0.3 s, SIGKILL whatever is still running.
3. Broadcast "torque enable = 0" (STS register 40) three times on the servo port, whoever else has it open.

    python3 torque_off.py [--port /dev/serial/by-id/...]   # default: the port in ~/johnny-agent/robot_config.json
"""
import argparse
import json
import pathlib
import subprocess
import time

PROCS = ("johnny-core", "johnny-sysid", "johnny-bus-bench")


def default_port() -> str:
    try:
        cfg = json.loads((pathlib.Path.home() / "johnny-agent" / "robot_config.json").read_text())
        return cfg["buses"]["main"]["port"]
    except Exception:
        return "/dev/ttyACM0"


def torque_off_packet() -> bytes:
    body = bytes([0xFE, 4, 0x03, 40, 0])  # broadcast id, length, WRITE, addr 40 (torque enable), value 0
    return b"\xff\xff" + body + bytes([~sum(body) & 0xFF])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=default_port())
    ap.add_argument("--baud", type=int, default=1_000_000)
    a = ap.parse_args()
    import serial  # pyserial

    t0 = time.monotonic()
    pattern = r"(^|/)(" + "|".join(PROCS) + r")( |$)"  # full command line: names over 15 chars defeat plain pkill
    subprocess.run(["pkill", "-INT", "-f", pattern], check=False)
    port = serial.Serial(a.port, a.baud, timeout=0.05)

    def broadcast():
        for _ in range(3):
            port.write(torque_off_packet())
            port.flush()
            time.sleep(0.005)

    broadcast()  # at once, in case the process is stuck
    time.sleep(0.3)
    subprocess.run(["pkill", "-KILL", "-f", pattern], check=False)
    broadcast()  # again, after nothing can send a new goal
    port.close()
    print(f"TORQUE OFF sent on {a.port} (first broadcast at once, second after {(time.monotonic() - t0) * 1000:.0f} ms)", flush=True)


if __name__ == "__main__":
    main()
