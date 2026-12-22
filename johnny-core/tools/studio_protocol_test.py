#!/usr/bin/env python3
"""Studio protocol acceptance test: johnny-agent's wire protocol, spoken by johnny-core --mock --studio.

Starts johnny-core on a copy of johnny-agent/robot_config.json and checks, over the WebSocket, what
johnny-agent/tests/test_agent.py checks in-process (square-pose zero, direction flip, ...) plus the Studio UI flows
(tests/smoke_ui.py: set position, registers, zero, config, wiggle, poses, gestures + stop), the v2 extras and the
authority rules. Needs Python `websockets` (johnny-studio/.venv has it):

  ../johnny-studio/.venv/bin/python tools/studio_protocol_test.py [--core build/johnny-core] [--port 8791]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import websockets

HERE = Path(__file__).resolve().parent
CORE_DIR = HERE.parent
AGENT_CFG = CORE_DIR.parent / "johnny-agent" / "robot_config.json"
FAILS: list[str] = []


def check(cond, what):
    print(("PASS  " if cond else "FAIL  ") + what)
    if not cond:
        FAILS.append(what)


def ticks_to_deg(ticks, zero, sign):
    return math.degrees(sign * (ticks - zero) * 2 * math.pi / 4096)


class Link:
    def __init__(self, ws):
        self.ws, self.rid, self.pending, self.tel, self.events, self.raw_tel = ws, 0, {}, None, [], None
        self.task = asyncio.create_task(self._rx())

    async def _rx(self):
        async for text in self.ws:
            m = json.loads(text)
            t = m.get("type")
            if t == "reply" and m.get("rid") in self.pending:
                self.pending.pop(m["rid"]).set_result(m)
            elif t == "telemetry":
                self.tel, self.raw_tel = m, text
            elif t == "event":
                self.events.append(m)

    async def call(self, cmd, timeout=10.0, **kw):
        self.rid += 1
        fut = asyncio.get_running_loop().create_future()
        self.pending[self.rid] = fut
        await self.ws.send(json.dumps({"cmd": cmd, "rid": self.rid, **kw}))
        return await asyncio.wait_for(fut, timeout)

    async def ok(self, cmd, **kw):
        r = await self.call(cmd, **kw)
        if not r["ok"]:
            raise AssertionError(f"{cmd}: {r.get('error')}")
        return r["result"]

    def servo(self, joint):
        return next(s for s in self.tel["servos"] if s["joint"] == joint)

    async def until(self, pred, timeout=5.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            try:
                if self.tel and pred():
                    return True
            except (KeyError, StopIteration, TypeError):
                pass
            await asyncio.sleep(0.05)
        return False


async def run(port, cfg_path):
    async with websockets.connect(f"ws://127.0.0.1:{port}", max_size=16 * 2**20) as ws:
        first = await ws.recv()
        hello = json.loads(first)
        check(first.startswith('{"type": "hello"') and hello["agent"] == "johnny-agent" and hello["impl"] == "johnny-core",
              "hello first, Python-style prefix, agent name Studio's discovery accepts")
        check(hello["mock"] is True and len(hello["config"]["joints"]) == 18 and "42" in hello["registers"]
              and hello["status_bits"]["5"] == "overload", "hello: mock, config, registers, status bits")
        L = Link(ws)
        check(await L.until(lambda: sum(s["ok"] for s in L.tel["servos"]) == 18, 5),
              "telemetry: 18/18 servos reply")
        check(L.raw_tel.startswith('{"type": "telemetry"') and L.tel["power"]["ok"] and L.tel["imu"]["ok"]
              and len(L.tel["imu"]["rpy_deg"]) == 3 and "core" in L.tel and "bus_errors" in L.tel,
              "telemetry: agent shape (power, imu, bus_errors) + core block")
        n0 = L.tel["core"]["loop"]["tick"]
        await asyncio.sleep(1.0)
        n1 = L.tel["core"]["loop"]["tick"]
        check(45 <= n1 - n0 <= 55, f"telemetry ~20 Hz over a 50 Hz loop (ticks/s {n1 - n0})")
        check((await L.ok("ping"))["mock"] is True, "ping")

        # ---- servo popup: set position 30 deg on L knee (UI flow)
        kn = next(j for j in hello["config"]["joints"] if j["name"] == "left-knee")
        await L.ok("set_position", id=kn["id"], deg=30)
        check(await L.until(lambda: abs(math.degrees(L.servo("left-knee")["q"]) - 30) < 1, 4),
              "set_position deg=30 -> left-knee reads 30 deg")
        check(L.servo("left-knee")["torque"] == 1 and L.tel["core"]["source"] == "operator",
              "torque on, the loop runs the operator source")

        # ---- registers
        regs = await L.ok("read_all_regs", id=kn["id"])
        check(len(regs) > 40 and regs["5"] == kn["id"], f"read_all_regs: {len(regs)} registers, id matches")
        await L.ok("write_reg", id=kn["id"], addr=41, value=33)
        check((await L.ok("read_reg", id=kn["id"], addr=41))["value"] == 33, "write_reg acc=33, read back")

        # ---- Mark zero = SQUARE pose (johnny-agent test_agent.py): present reads square_deg, limits unchanged
        for method in ("servo", "software"):
            await L.ok("torque", ids="all", on=False)
            await asyncio.sleep(0.2)
            lim = (kn["min_deg"], kn["max_deg"])
            res = await L.ok("set_zero", id=kn["id"], method=method)
            cfg = await L.ok("get_config")
            k2 = next(j for j in cfg["joints"] if j["name"] == "left-knee")
            q = ticks_to_deg(res["present"], k2["zero_ticks"], k2["sign"])
            check(abs(q - k2["square_deg"]) < 0.1 and (k2["min_deg"], k2["max_deg"]) == lim,
                  f"set_zero {method}: the square pose reads {q:.2f} (square {k2['square_deg']}), limits kept")
            check(await L.until(lambda: abs(math.degrees(L.servo("left-knee")["q"]) - k2["square_deg"]) < 0.5, 3),
                  f"set_zero {method}: telemetry q follows the new zero")

        # ---- direction flip pivots about the square pose; limits are NOT mirrored (agent bug not copied)
        rk = next(j for j in (await L.ok("get_config"))["joints"] if j["name"] == "right-knee")
        await L.ok("set_zero", id=rk["id"], method="software")
        present = (await L.ok("read_reg", id=rk["id"], addr=56))["value"]
        lim = (rk["min_deg"], rk["max_deg"])
        for sign in (-1, 1):
            j = await L.ok("update_joint", name="right-knee", fields={"sign": sign})
            q = ticks_to_deg(present, j["zero_ticks"], j["sign"])
            check(j["sign"] == sign and abs(q - j["square_deg"]) < 0.1 and (j["min_deg"], j["max_deg"]) == lim,
                  f"update_joint sign {sign:+d}: marked pose still reads {q:.2f}, limits {j['min_deg']}..{j['max_deg']} kept")

        # ---- settings: rest pose, zero +100 ticks keeps limits / rest physical (smoke_ui semantics)
        j = await L.ok("update_joint", name="left-knee", fields={"rest_deg": 12})
        z0, lo0 = j["zero_ticks"], j["min_deg"]
        j = await L.ok("update_joint", name="left-knee", fields={"zero_ticks": z0 + 100})
        check(abs(j["rest_deg"] - (12 - 8.79)) < 0.1 and abs(j["min_deg"] - (lo0 - 8.79)) < 0.1,
              "update_joint zero +100: rest and limits shift -8.79 deg (same physical spot)")
        await L.ok("update_joint", name="left-knee", fields={"zero_ticks": z0, "rest_deg": None, "startup_deg": None})
        saved = json.loads(Path(cfg_path).read_text())
        check(next(x for x in saved["joints"] if x["name"] == "left-knee")["zero_ticks"] == z0
              and list(Path(cfg_path).parent.glob(Path(cfg_path).name + ".bak-*")), "config file saved, backup made")

        # ---- wiggle, rest pose
        wg = await L.ok("wiggle", id=4)
        check(wg["id"] == 4 and "present" in wg, "wiggle id 4")
        await L.ok("update_joint", name="left-knee", fields={"rest_deg": 40})
        await L.ok("go_pose", pose="rest")
        check(await L.until(lambda: abs(math.degrees(L.servo("left-knee")["q"]) - 40) < 2, 8), "go_pose rest -> knee 40 deg")
        await L.ok("update_joint", name="left-knee", fields={"rest_deg": None})

        # ---- gesture on the robot, then stop
        wave = json.loads((CORE_DIR.parent / "johnny-studio" / "gestures" / "wave.gesture.json").read_text())
        L.events.clear()
        await L.ok("play_gesture", gesture=wave)
        check(await L.until(lambda: L.tel["gesture"] and L.tel["gesture"]["t"] > 0.3, 5), "play_gesture: telemetry gesture.t > 0.3")
        await L.ok("stop")
        check(await L.until(lambda: L.tel["gesture"] is None, 3), "stop ends the gesture")
        ev = [e["event"] for e in L.events]
        check("gesture_started" in ev and "gesture_stopped" in ev, f"gesture events {ev}")

        # ---- scan (service window)
        sc = await L.ok("scan", timeout=20)
        ids = sorted(j["id"] for j in hello["config"]["joints"])
        check(sorted(next(iter(sc.values()))) == ids and L.tel["bus_errors"][next(iter(sc))] < 50,
              "scan finds the 18 configured ids; timeouts not counted as bus errors")

        # ---- v2: skills + authority
        skills = hello.get("skills") or []
        if "walk" in skills:
            await L.ok("torque", ids="all", on=False)
            await asyncio.sleep(0.3)
            r = await L.call("skill", name="walk", vx=0.1)
            check(r["ok"] or "rejected" in r.get("error", ""), f"skill walk answered: {r.get('result') or r.get('error')}")
            if r["ok"] and await L.until(lambda: L.tel["core"]["studio_blocked"] != "", 3):
                for cmd, kw in (("set_joints", {"q": {"left-knee": 0.3}}), ("set_position", {"id": kn["id"], "deg": 10}),
                                ("read_reg", {"id": kn["id"], "addr": 56}), ("play_gesture", {"gesture": wave})):
                    rr = await L.call(cmd, **kw)
                    check(not rr["ok"] and ("refused" in rr["error"] or "active" in rr["error"]),
                          f"while walking, {cmd} is refused: {rr.get('error', '')[:70]}")
                st = await L.ok("stop")
                check("stopped" in st, f"stop while walking -> skill stop ({st})")
                await L.ok("torque", ids="all", on=False)  # always wins
                check(await L.until(lambda: L.tel["core"]["source"] == "monitor", 3), "torque off all -> monitor")
        await L.ok("estop")
        check(await L.until(lambda: "estop" in L.tel["core"]["flags"].lower(), 2), "estop latches")
        rr = await L.call("set_joints", q={"left-knee": 0.2})
        check(not rr["ok"] and "latched" in rr["error"], "motion refused while e-stop is latched")
        await L.ok("clear_faults")
        check(await L.until(lambda: L.tel["core"]["studio_blocked"] == "", 2), "clear_faults releases")
        check(isinstance((await L.ok("loop_stats")).get("nodes"), list), "loop_stats")

        # ---- the 50 Hz loop never overran with Studio polling
        check(L.tel["core"]["loop"]["overruns"] == 0, f"0 overruns ({L.tel['core']['loop']['overruns']})")
        L.task.cancel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", default=str(CORE_DIR / "build" / "johnny-core"))
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--no-skills", action="store_true")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="studio-proto-"))
    cfg = tmp / "robot_config.json"
    shutil.copy(AGENT_CFG, cfg)
    argv = [a.core, "--mock", "--config", str(cfg), "--studio", str(a.port), "--studio-host", "127.0.0.1",
            "--rt-config", str(CORE_DIR / "config" / "rt_loop.json"), "--calib-s", "0.2", "--report-s", "1000"]
    if not a.no_skills:
        argv += ["--skills", str(CORE_DIR / "config" / "skills.json")]
    proc = subprocess.Popen(argv, cwd=str(CORE_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(100):
            try:
                import socket
                socket.create_connection(("127.0.0.1", a.port), 0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        asyncio.run(run(a.port, str(cfg)))
    except Exception as e:
        FAILS.append(f"{type(e).__name__}: {e}")
        print(f"FAIL  {type(e).__name__}: {e}")
    finally:
        proc.terminate()
        out = proc.communicate(timeout=10)[0]
        tail = [l for l in out.splitlines() if l.startswith(("loop:", "bus:", "ALERT critical"))]
        print("\n".join(tail))
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
