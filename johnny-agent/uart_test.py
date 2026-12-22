#!/usr/bin/env python3
"""Test the wired dock UART (TX/RX) between the Pi and the other end (Mac USB-serial adapter, dock board...).

Three ways to run it:

  1. loopback   one side alone. Put a jumper wire from this port's TX to its own RX
                (Pi: GPIO14/pin 8 -> GPIO15/pin 10), then:
                    python3 uart_test.py loopback
                    python3 uart_test.py loopback --sweep        # try 115200 ... 921600

  2. echo+ping  the real cable, both directions. On the Pi:
                    python3 uart_test.py echo
                and on the Mac (adapter port, same baud):
                    python3 uart_test.py ping --port /dev/cu.usbserial-XXXX
                ping sends numbered, CRC-checked packets; echo sends every byte straight back.
                The echo side prints how many bytes it received, so if ping gets nothing back you
                can tell which wire is broken (see the hints at the end of the run).

  3. selftest   no hardware: checks this script itself over a pseudo-terminal.
                    python3 uart_test.py selftest

Wiring reminder: TX on one end goes to RX on the other (crossed), and the two GNDs must be joined.
Pi UART pins are 3.3 V: never connect a 5 V TX to the Pi's RX.
Stop johnny-agent first if it was started with --uart (it holds /dev/serial0):
    sudo systemctl stop johnny-agent@$USER
Exit code: 0 = pass, 1 = fail.
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib

try:
    import serial
except ImportError:
    sys.exit("needs pyserial:  pip install pyserial")

DEFAULT_PORT = "/dev/serial0"
DEFAULT_BAUD = 921600
SWEEP_BAUDS = [115200, 230400, 460800, 921600]
MAGIC = b"\xA5\x5A"
HDR = struct.Struct("<2sIH")  # magic, seq, payload length


# ---------------------------------------------------------------- helpers

def frame(seq: int, payload: bytes) -> bytes:
    body = HDR.pack(MAGIC, seq, len(payload)) + payload
    return body + struct.pack("<I", zlib.crc32(body))


def wire_time(nbytes: int, baud: int) -> float:
    """Seconds to clock nbytes over the wire (8N1 = 10 bits a byte)."""
    return nbytes * 10 / baud


def read_exact(ser, n: int, timeout: float) -> bytes:
    end = time.monotonic() + timeout
    buf = bytearray()
    while len(buf) < n and time.monotonic() < end:
        chunk = ser.read(n - len(buf))
        if chunk:
            buf += chunk
    return bytes(buf)


def preflight(port: str) -> None:
    """Warn about the usual reasons a Pi UART stays silent. Never fails the run."""
    real = os.path.realpath(port)
    try:
        cmdline = open("/proc/cmdline").read()
        base = os.path.basename(real)
        if any(f"console={n}" in cmdline for n in ("serial0", "ttyAMA0", "ttyS0", base)):
            print(f"! the Linux serial console is on this UART ({real}); it will eat bytes. "
                  "Turn it off: sudo raspi-config nonint do_serial_cons 1, then reboot.")
    except OSError:
        pass  # not Linux
    if shutil.which("lsof"):
        try:
            out = subprocess.run(["lsof", "-t", real], capture_output=True, text=True, timeout=3).stdout.split()
        except Exception:
            out = []
        others = [p for p in out if p != str(os.getpid())]
        if others:
            print(f"! {real} is already open by process {', '.join(others)} "
                  "(johnny-agent --uart?). Stop it first or the bytes are shared.")


def open_port(port: str, baud: int, timeout: float = 0.05):
    try:
        ser = serial.Serial(port, baud, timeout=timeout, write_timeout=2)
    except (serial.SerialException, OSError) as e:
        sys.exit(f"cannot open {port}: {e}")
    ser.reset_input_buffer()
    ser.reset_output_buffer()
    return ser


# ---------------------------------------------------------------- tests

def loopback(ser, count: int, size: int, quiet: bool = False) -> dict:
    """TX jumpered to RX on the same port: everything written must come straight back."""
    baud = ser.baudrate
    ser.reset_input_buffer()
    sent = recv = bad = short = 0
    t0 = time.monotonic()
    for _ in range(count):
        data = os.urandom(size)
        ser.write(data)
        ser.flush()
        got = read_exact(ser, size, wire_time(size, baud) * 3 + 0.1)
        sent += size
        recv += len(got)
        bad += sum(a != b for a, b in zip(data, got))
        short += len(got) < size
    dt = time.monotonic() - t0
    r = dict(baud=baud, sent=sent, recv=recv, bad=bad, short=short, kbps=recv * 10 / dt / 1000 if dt else 0)
    r["ok"] = recv == sent and bad == 0
    if not quiet:
        print(f"loopback @ {baud}: sent {sent} B, got back {recv} B, {bad} wrong bytes, "
              f"{short}/{count} blocks short, {r['kbps']:.0f} kbit/s")
    return r


def echo(ser, seconds: float = 0) -> int:
    """Send every received byte straight back. Ctrl-C to stop."""
    print(f"echo on {ser.port} @ {ser.baudrate}: waiting for bytes (Ctrl-C to stop)")
    total = 0
    last_print = 0.0
    t_end = time.monotonic() + seconds if seconds else None
    try:
        while t_end is None or time.monotonic() < t_end:
            data = ser.read(ser.in_waiting or 1)
            if data:
                ser.write(data)
                total += len(data)
            now = time.monotonic()
            if now - last_print > 1:
                print(f"\r  received and echoed {total} bytes", end="", flush=True)
                last_print = now
    except KeyboardInterrupt:
        pass
    print(f"\r  received and echoed {total} bytes")
    if total == 0:
        print("  nothing arrived here: the other end's TX -> this end's RX wire (or GND) is the suspect.")
    return 0


def ping(ser, count: int, size: int, interval: float) -> dict:
    """Numbered, CRC-checked packets to an `echo` peer; measures loss, corruption and round-trip time."""
    baud = ser.baudrate
    rtts, lost, corrupt, any_bytes = [], 0, 0, 0
    ser.reset_input_buffer()
    for seq in range(count):
        pkt = frame(seq, os.urandom(size))
        t = time.perf_counter()
        ser.write(pkt)
        ser.flush()
        reply = read_exact(ser, len(pkt), wire_time(len(pkt), baud) * 2 * 3 + 0.2)
        any_bytes += len(reply)
        if len(reply) < len(pkt):
            lost += 1
            time.sleep(0.05)
            ser.reset_input_buffer()  # drop a late half-reply so the next packet lines up
        elif reply != pkt:
            corrupt += 1
            time.sleep(0.05)
            ser.reset_input_buffer()
        else:
            rtts.append((time.perf_counter() - t) * 1000)
        if interval:
            time.sleep(interval)
    ok = len(rtts)
    r = dict(baud=baud, count=count, ok=ok, lost=lost, corrupt=corrupt, any_bytes=any_bytes)
    print(f"ping @ {baud}: {count} packets of {len(pkt)} B -> {ok} good, {lost} lost, {corrupt} corrupted")
    if rtts:
        rtts.sort()
        print(f"  round trip ms: min {rtts[0]:.2f}  median {rtts[len(rtts) // 2]:.2f}  max {rtts[-1]:.2f}"
              f"  (wire time alone {wire_time(len(pkt), baud) * 2000:.2f})")
    r["pass"] = ok == count
    return r


# ---------------------------------------------------------------- verdicts

def explain_loopback(r: dict) -> None:
    if r["ok"]:
        print("PASS: this port's TX and RX both work at", r["baud"])
    elif r["recv"] == 0:
        print("FAIL: nothing came back.\n"
              "  - is the jumper really on TX->RX of THIS port? (Pi: pin 8 -> pin 10)\n"
              "  - is the UART enabled (enable_uart=1) and the serial console off?\n"
              "  - is another program (johnny-agent --uart) reading the port?")
    elif r["bad"] or r["short"]:
        print("FAIL: bytes came back but some were wrong or missing.\n"
              "  - try a lower speed:  --sweep  or  --baud 115200\n"
              "  - on a Pi 4 the mini-UART changes speed with the CPU clock: use the PL011 "
              "(dtoverlay=miniuart-bt, which install_pi.sh sets)")


def explain_ping(r: dict) -> None:
    if r["pass"]:
        print("PASS: both wires work: this TX -> their RX, and their TX -> this RX, at", r["baud"])
    elif r["any_bytes"] == 0:
        print("FAIL: no reply at all. Look at the echo side's byte counter:\n"
              "  - it counted 0 bytes   -> THIS end's TX -> THEIR RX wire (or GND) is broken, or TX/RX not crossed\n"
              "  - it counted bytes     -> THEIR TX -> THIS end's RX wire is broken\n"
              "  - also: same --baud on both ends? echo actually running? GNDs joined?")
    elif r["corrupt"] and not r["ok"]:
        print("FAIL: replies arrive but are garbled: usually a baud mismatch or a missing ground.")
    else:
        print("FLAKY: some packets lost or corrupted: check the ground wire, cable length and connectors, "
              "or try a lower --baud on both ends.")


# ---------------------------------------------------------------- self-test (no hardware)

def selftest() -> int:
    import tty
    master, slave = os.openpty()
    tty.setraw(slave)
    name = os.ttyname(slave)
    stop = threading.Event()

    def echo_master():  # the "other end": bounce everything back
        import select
        while not stop.is_set():
            if select.select([master], [], [], 0.05)[0]:
                try:
                    os.write(master, os.read(master, 4096))
                except OSError:
                    return

    th = threading.Thread(target=echo_master, daemon=True)
    th.start()
    ser = open_port(name, 115200)
    lb = loopback(ser, 20, 256)
    pg = ping(ser, 50, 64, 0)
    stop.set()
    ser.close()
    ok = lb["ok"] and pg["pass"]
    print("selftest", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["loopback", "echo", "ping", "selftest"])
    ap.add_argument("--port", default=DEFAULT_PORT, help=f"serial port (default {DEFAULT_PORT})")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD, help=f"default {DEFAULT_BAUD} (the dock link speed)")
    ap.add_argument("--count", type=int, default=200, help="blocks / packets to send (default 200)")
    ap.add_argument("--size", type=int, default=256, help="bytes per block / packet payload (default 256)")
    ap.add_argument("--interval", type=float, default=0.0, help="ping: seconds between packets")
    ap.add_argument("--seconds", type=float, default=0, help="echo: stop after this long (default: until Ctrl-C)")
    ap.add_argument("--sweep", action="store_true", help="loopback: try " + ", ".join(map(str, SWEEP_BAUDS)))
    a = ap.parse_args()

    if a.mode == "selftest":
        return selftest()

    preflight(a.port)
    if a.mode == "loopback" and a.sweep:
        results = []
        for b in SWEEP_BAUDS:
            ser = open_port(a.port, b)
            results.append(loopback(ser, max(20, a.count // 4), a.size))
            ser.close()
        good = [r["baud"] for r in results if r["ok"]]
        print("works at:", ", ".join(map(str, good)) if good else "none")
        explain_loopback(results[-1] if not good else max((r for r in results if r["ok"]), key=lambda r: r["baud"]))
        return 0 if good else 1

    ser = open_port(a.port, a.baud)
    try:
        if a.mode == "echo":
            return echo(ser, a.seconds)
        if a.mode == "loopback":
            r = loopback(ser, a.count, a.size)
            explain_loopback(r)
            return 0 if r["ok"] else 1
        r = ping(ser, a.count, min(a.size, 1024), a.interval)
        explain_ping(r)
        return 0 if r["pass"] else 1
    finally:
        ser.close()


if __name__ == "__main__":
    sys.exit(main())
