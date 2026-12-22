"""Johnny Studio backend (runs on the Mac).

* serves the three.js UI (studio/web) and the exported model (cache/model.json + cache/meshes.bin)
* keeps ONE link to the robot agent — WebSocket (WiFi) or serial (dock) — and relays messages to/from the UI
* stores gesture files in johnny-studio/gestures/*.gesture.json
* can start a local mock robot (agent --mock) for testing without hardware

UI <-> server WebSocket /ws:
  UI sends robot commands unchanged ({"cmd": "set_position", ...}) -> forwarded to the robot
  UI sends studio commands {"cmd": "studio.*", "rid": n}     -> answered here
  server pushes robot messages unchanged + {"type": "link", "state": "...", "target": "..."}
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from aiohttp import web, WSMsgType

import model_export

log = logging.getLogger("studio")
ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = ROOT.parent / "johnny-agent"          # the Pi agent (its --mock mode is Studio's mock robot)
WEB = ROOT / "studio" / "web"
GESTURES = ROOT / "gestures"
SETTINGS = ROOT / "studio" / "cache" / "settings.json"
MOCK_PORT = 8767                                  # not 8766: that is johnny-core's planner port
SLOW_CMDS = {"studio.discover", "studio.ble_wifi"}


# ------------------------------------------------------------------ find Johnny agents on the local network
def local_networks(max_hosts=1024):
    """IPv4 networks of this Mac's active interfaces (from ifconfig), each capped at max_hosts around our address."""
    import ipaddress
    out = []
    try:
        text = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=3).stdout
    except Exception:
        return out
    for m in re.finditer(r"inet (\d+\.\d+\.\d+\.\d+) netmask (0x[0-9a-f]+|\d+\.\d+\.\d+\.\d+)", text):
        ip, mask = m.group(1), m.group(2)
        if ip.startswith(("127.", "169.254.")):
            continue
        if mask.startswith("0x"):
            mask = str(ipaddress.IPv4Address(int(mask, 16)))
        net = ipaddress.ip_interface(f"{ip}/{mask}").network
        while net.num_addresses > max_hosts:  # e.g. a /16: only scan the /22 we are in
            net = ipaddress.ip_interface(f"{ip}/{net.prefixlen + 1}").network
        out.append((ip, net))
    return out


async def discover(port=8765, timeout=0.5):
    """Find Johnny agents: TCP-probe every address of the local networks on the agent port, then confirm with the
    agent's WebSocket hello (agent == 'johnny-agent'), so other devices that happen to use the port are ignored."""
    import aiohttp
    nets = local_networks()
    sem = asyncio.Semaphore(256)

    async def open_port(host):
        async with sem:
            try:
                _, w = await asyncio.wait_for(asyncio.open_connection(str(host), port), timeout)
                w.close()
                return str(host)
            except Exception:
                return None

    hosts = [h for own, net in nets for h in net.hosts() if str(h) != own]
    t0 = time.monotonic()
    candidates = [h for h in await asyncio.gather(*(open_port(h) for h in hosts)) if h]

    async def hello(session, ip):
        try:
            async with session.ws_connect(f"ws://{ip}:{port}", timeout=aiohttp.ClientWSTimeout(ws_close=1)) as ws:
                m = await ws.receive_json(timeout=2.5)
                if m.get("type") != "hello" or m.get("agent") != "johnny-agent":
                    return None
                name = m.get("host")
                url = f"ws://{ip}:{port}"
                if name:  # prefer the .local name: the IP can change (DHCP), the name does not
                    try:
                        infos = await asyncio.wait_for(asyncio.get_running_loop().getaddrinfo(f"{name}.local", port), 2)
                        if any(i[4][0] == ip for i in infos):
                            url = f"ws://{name}.local:{port}"
                    except Exception:
                        pass
                joints = (m.get("config") or {}).get("joints") or []
                return dict(ip=ip, host=name, url=url, mock=bool(m.get("mock")), joints=len(joints))
        except Exception:
            return None

    async with aiohttp.ClientSession() as session:
        found = [r for r in await asyncio.gather(*(hello(session, ip) for ip in candidates)) if r]
    found.sort(key=lambda r: (r["host"] or "", r["ip"]))
    return dict(found=found, scanned=len(hosts), networks=[str(n) for _, n in nets],
                seconds=round(time.monotonic() - t0, 1))


class RobotLink:
    def __init__(self, broadcast):
        self.broadcast = broadcast
        self.target: str | None = None
        self.state = "disconnected"
        self.task: asyncio.Task | None = None
        self._send = None
        self.hello = None
        self.last_rx = 0.0
        self.recorder = None  # set by Studio: callable(dict) for telemetry rows

    async def set_state(self, state, detail=""):
        self.state = state
        await self.broadcast(dict(type="link", state=state, target=self.target, detail=detail))

    async def connect(self, target: str):
        await self.disconnect()
        self.target = target
        self.task = asyncio.create_task(self._run(target))

    async def disconnect(self):
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):
                pass
        self.task, self._send, self.hello = None, None, None
        if self.state != "disconnected":
            await self.set_state("disconnected")

    async def send(self, text: str):
        if not self._send:
            raise ConnectionError("robot not connected")
        await self._send(text)

    async def _on_rx(self, text: str):
        self.last_rx = time.time()
        if '"type": "hello"' in text[:40] or '"type":"hello"' in text[:40]:
            self.hello = json.loads(text)
        elif self.recorder and text.startswith('{"type": "telemetry"'):
            self.recorder(json.loads(text))
        await self.broadcast(text)

    async def _run(self, target):
        import aiohttp
        while True:
            try:
                await self.set_state("connecting")
                if target.startswith("serial:"):
                    await self._run_serial(target[7:])
                else:
                    async with aiohttp.ClientSession() as s:
                        async with s.ws_connect(target, heartbeat=5, max_msg_size=16 * 2**20, timeout=4) as ws:
                            self._send = ws.send_str
                            await self.set_state("connected")
                            async for msg in ws:
                                if msg.type == WSMsgType.TEXT:
                                    await self._on_rx(msg.data)
                                elif msg.type in (WSMsgType.CLOSED, WSMsgType.ERROR):
                                    break
                await self.set_state("retrying", "link closed")
            except asyncio.CancelledError:
                raise
            except Exception as e:
                await self.set_state("retrying", f"{type(e).__name__}: {e}")
            self._send = None
            await asyncio.sleep(2)

    async def _run_serial(self, spec):
        import serial
        port, _, baud = spec.partition("@")
        ser = serial.Serial(port, int(baud or 921600), timeout=0.2)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def reader():
            buf = b""
            while not stop.is_set():
                try:
                    buf += ser.read(ser.in_waiting or 1)
                except Exception as e:
                    loop.call_soon_threadsafe(q.put_nowait, e); return
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        loop.call_soon_threadsafe(q.put_nowait, line.decode(errors="replace"))

        threading.Thread(target=reader, daemon=True).start()
        wlock = asyncio.Lock()

        async def send(text):
            async with wlock:
                await asyncio.to_thread(ser.write, text.encode() + b"\n")

        self._send = send
        try:
            await send('{"cmd":"hello"}')
            await self.set_state("connected")
            while True:
                item = await q.get()
                if isinstance(item, Exception):
                    raise item
                if item.startswith("{"):
                    await self._on_rx(item)
        finally:
            stop.set(); ser.close()


class Studio:
    def __init__(self):
        self.uis: set[web.WebSocketResponse] = set()
        self.link = RobotLink(self.broadcast)
        self.mock_proc: subprocess.Popen | None = None
        self.tasks: set[asyncio.Task] = set()
        GESTURES.mkdir(exist_ok=True)

    @staticmethod
    async def _ble_scan():
        """Bluetooth half of Scan network. Never fails the LAN scan: a Bluetooth problem comes back as ble_error."""
        try:
            import ble_client
            return {"ble": await ble_client.scan()}
        except Exception as e:
            log.info("Bluetooth scan: %s: %s", type(e).__name__, e)
            return {"ble": [], "ble_error": str(e) or type(e).__name__}

    async def broadcast(self, msg):
        text = msg if isinstance(msg, str) else json.dumps(msg)
        for ws in list(self.uis):
            try:
                await ws.send_str(text)
            except Exception:
                self.uis.discard(ws)

    # ------------------------------------------------------------- studio commands
    def settings(self):
        try:
            return json.loads(SETTINGS.read_text())
        except Exception:
            return {"target": "ws://johnny.local:8765"}

    def save_settings(self, **kw):
        s = {**self.settings(), **kw}
        SETTINGS.parent.mkdir(exist_ok=True); SETTINGS.write_text(json.dumps(s))

    @staticmethod
    def _gesture_path(name: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_\- ]", "_", name).strip() or "gesture"
        return GESTURES / f"{safe}.gesture.json"

    async def studio_cmd(self, msg):
        c = msg["cmd"][7:]
        if c == "status":
            return dict(link=self.link.state, target=self.link.target, hello=self.link.hello,
                        settings=self.settings(), mock_running=bool(self.mock_proc and self.mock_proc.poll() is None))
        if c == "connect":
            self.save_settings(target=msg["target"], autoconnect=True)
            await self.link.connect(msg["target"]); return {"target": msg["target"]}
        if c == "disconnect":
            self.save_settings(autoconnect=False)
            await self.link.disconnect(); return {}
        if c == "start_mock":
            if not (self.mock_proc and self.mock_proc.poll() is None):
                self.mock_proc = subprocess.Popen([sys.executable, str(AGENT_DIR / "johnny_agent.py"), "--mock",
                                                   "--port", str(MOCK_PORT), "--host", "127.0.0.1",
                                                   "--config", str(self._mock_cfg())],
                                                  cwd=str(AGENT_DIR), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                await asyncio.sleep(1.0)
            target = f"ws://127.0.0.1:{MOCK_PORT}"
            self.save_settings(autoconnect=False)
            await self.link.connect(target); return {"target": target}
        if c == "discover":  # the LAN and Bluetooth (Johnnys waiting for Wi-Fi setup) at the same time
            lan, ble = await asyncio.gather(discover(port=int(msg.get("port", 8765))), self._ble_scan())
            return {**lan, **ble}
        if c == "ble_wifi":  # send an SSID + password to a Johnny in Bluetooth setup mode, wait until it joined
            import ble_client

            async def progress(st):
                await self.broadcast(dict(type="ble_wifi", address=msg["address"], **st))
            return await ble_client.provision(msg["address"], msg["ssid"], msg.get("psk", ""), on_status=progress)
        if c == "ports":
            from serial.tools import list_ports
            return [dict(device=p.device, desc=p.description) for p in list_ports.comports()
                    if "Bluetooth" not in p.device]
        if c == "list_gestures":
            out = []
            for p in sorted(GESTURES.glob("*.gesture.json")):
                try:
                    g = json.loads(p.read_text())
                    out.append(dict(file=p.name, name=g.get("name", p.stem), keyframes=len(g.get("keyframes", [])),
                                    duration=max([k["t"] for k in g.get("keyframes", [])] or [0]), mtime=p.stat().st_mtime))
                except Exception as e:
                    out.append(dict(file=p.name, error=str(e)))
            return out
        if c == "save_gesture":
            g = msg["gesture"]
            p = self._gesture_path(g.get("name", "gesture"))
            g = {**g, "format": "johnny-gesture", "version": 1, "saved": time.strftime("%Y-%m-%dT%H:%M:%S")}
            p.write_text(json.dumps(g, indent=1)); return {"file": p.name, "path": str(p)}
        if c == "load_gesture":
            return json.loads((GESTURES / Path(msg["file"]).name).read_text())
        if c == "record_start":
            return self.record_start()
        if c == "record_stop":
            return self.record_stop()
        if c == "simulate":
            import physics
            return await asyncio.to_thread(physics.simulate, msg["gesture"], msg.get("start_q", {}))
        if c == "delete_gesture":
            (GESTURES / Path(msg["file"]).name).unlink(); return {}
        raise ValueError(f"unknown studio cmd {c}")

    def record_start(self):
        """Telemetry -> recordings/<time>.csv: one row per frame, power + IMU + per-servo q/goal/load/current/temp."""
        import csv
        self.record_stop()
        d = ROOT / "recordings"; d.mkdir(exist_ok=True)
        path = d / time.strftime("telemetry_%Y%m%d_%H%M%S.csv")
        f = open(path, "w", newline=""); w = csv.writer(f)
        state = dict(path=path, f=f, w=w, rows=0, header=None)

        def rec(t):
            per = sorted(t["servos"], key=lambda s: s["id"])
            if state["header"] is None:
                state["header"] = ["t", "bus_v", "current_a", "power_w", "roll", "pitch", "yaw"] + [
                    f"{s['joint']}.{k}" for s in per for k in ("q", "q_goal", "load", "current_ma", "temp", "status")]
                w.writerow(state["header"])
            p, i = t.get("power", {}), t.get("imu", {})
            rpy = i.get("rpy_deg") or [None] * 3
            w.writerow([round(t["t"], 3), p.get("bus_v"), p.get("current_a"), p.get("power_w"), *rpy] +
                       [s.get(k) for s in per for k in ("q", "q_goal", "load", "current_ma", "temp", "status")])
            state["rows"] += 1

        self.rec_state = state
        self.link.recorder = rec
        return {"file": f"recordings/{path.name}"}

    def record_stop(self):
        st = getattr(self, "rec_state", None)
        self.link.recorder = None
        if not st:
            return {"file": None, "rows": 0}
        st["f"].close(); self.rec_state = None
        return {"file": f"recordings/{st['path'].name}", "rows": st["rows"]}

    def _mock_cfg(self) -> Path:
        """The mock robot uses its own copy of the config so 'set zero' tests never touch johnny-agent/robot_config.json."""
        p = ROOT / "studio" / "cache" / "mock_robot_config.json"
        if not p.exists():
            p.write_text((AGENT_DIR / "robot_config.json").read_text())
        return p

    # ------------------------------------------------------------- http
    async def _reply(self, ws, msg):
        try:
            res = dict(type="reply", rid=msg.get("rid"), ok=True, result=await self.studio_cmd(msg))
        except Exception as e:
            res = dict(type="reply", rid=msg.get("rid"), ok=False, error=f"{type(e).__name__}: {e}")
        if not ws.closed:
            await ws.send_json(res)

    async def ws_handler(self, request):
        ws = web.WebSocketResponse(heartbeat=10, max_msg_size=16 * 2**20)
        await ws.prepare(request)
        self.uis.add(ws)
        await ws.send_json(dict(type="link", state=self.link.state, target=self.link.target))
        if self.link.hello:
            await ws.send_json(self.link.hello)
        try:
            async for m in ws:
                if m.type != WSMsgType.TEXT:
                    continue
                msg = json.loads(m.data)
                if str(msg.get("cmd", "")).startswith("studio."):
                    if msg["cmd"] in SLOW_CMDS:  # seconds to a minute: do not hold up this UI's other commands
                        task = asyncio.create_task(self._reply(ws, msg)); self.tasks.add(task)
                        task.add_done_callback(self.tasks.discard)
                    else:
                        await self._reply(ws, msg)
                else:
                    try:
                        await self.link.send(m.data)
                    except Exception as e:
                        await ws.send_json(dict(type="reply", rid=msg.get("rid"), ok=False, error=str(e)))
        finally:
            self.uis.discard(ws)
        return ws

    def app(self):
        cache = model_export.CACHE
        mj = cache / "model.json"
        if not mj.exists() or not (cache / "meshes.bin").exists():
            log.info("exporting model from %s", model_export.DEFAULT_XML)
            model_export.export()

        async def index(_):
            return web.FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})

        async def on_shutdown(_):
            await self.link.disconnect()
            if self.mock_proc:
                self.mock_proc.terminate()

        app = web.Application()
        app.router.add_get("/", index)
        app.router.add_get("/ws", self.ws_handler)
        app.router.add_get("/model.json", lambda r: web.FileResponse(mj))
        app.router.add_get("/meshes.bin", lambda r: web.FileResponse(cache / "meshes.bin"))
        app.router.add_static("/web/", WEB)
        app.on_shutdown.append(on_shutdown)
        return app


def make_app(autoconnect=True):
    studio = Studio()
    app = studio.app()

    async def startup(_):
        if autoconnect and studio.settings().get("autoconnect"):
            await studio.link.connect(studio.settings()["target"])
    app.on_startup.append(startup)
    return app


def run(port=8710, autoconnect=True):
    """autoconnect=False for test servers: they must never reach the real robot on their own."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    web.run_app(make_app(autoconnect), host="127.0.0.1", port=port,
                print=lambda *a: log.info("Johnny Studio on http://127.0.0.1:%d", port))


def start_in_thread(port=8710) -> threading.Event:
    """Run the server on a background thread (for the desktop window). Returns an event set once it listens."""
    ready = threading.Event()

    def target():
        loop = asyncio.new_event_loop(); asyncio.set_event_loop(loop)
        runner = web.AppRunner(make_app())
        loop.run_until_complete(runner.setup())
        loop.run_until_complete(web.TCPSite(runner, "127.0.0.1", port).start())
        ready.set()
        loop.run_forever()

    threading.Thread(target=target, daemon=True, name="studio-server").start()
    return ready


if __name__ == "__main__":
    run()
