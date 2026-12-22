"""Studio half of the Bluetooth Wi-Fi setup (protocol: johnny-agent/ble_setup.py): find Johnnys in setup mode, send one
an SSID + password and wait until it has joined. Uses bleak (CoreBluetooth on macOS)."""
import asyncio
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "johnny-agent"))  # monorepo: ../../johnny-agent
import ble_setup as proto  # noqa: E402  (protocol half only: no dbus here)


def bluetooth_blocked() -> str | None:
    """Inside Johnny Studio.app, macOS kills the process on the first Bluetooth call unless Info.plist says why it
    wants Bluetooth. An app built before that key was added must be rebuilt: say so instead of crashing."""
    if sys.platform != "darwin":
        return None
    try:
        from Foundation import NSBundle
        b = NSBundle.mainBundle()
        if b.bundleIdentifier() == "local.johnny.studio" and not b.objectForInfoDictionaryKey_("NSBluetoothAlwaysUsageDescription"):
            return "this Johnny Studio.app was built without Bluetooth permission: run scripts/build_app.sh and reopen it"
    except Exception:
        pass
    return None


async def scan(timeout=4.0) -> list[dict]:
    """Johnnys advertising the setup service: [{address, name, rssi}] (address is a CoreBluetooth UUID on macOS)."""
    if msg := bluetooth_blocked():
        raise RuntimeError(msg)
    from bleak import BleakScanner
    found = await BleakScanner.discover(timeout=timeout, service_uuids=[proto.SERVICE_UUID], return_adv=True)
    out = [dict(address=d.address, name=a.local_name or d.name or "Johnny", rssi=a.rssi) for d, a in found.values()
           if proto.SERVICE_UUID in [u.lower() for u in a.service_uuids]]
    return sorted(out, key=lambda x: -(x["rssi"] or -999))


async def provision(address: str, ssid: str, psk: str, timeout=75.0, on_status=None) -> dict:
    """Send the network to the Johnny at `address` and wait for it to join. Returns the final STATUS
    ({"state": "connected", "ssid", "ip"} or {"state": "failed", "error"}) plus "host" and "port"."""
    proto.check_network(ssid, psk)
    if msg := bluetooth_blocked():
        raise RuntimeError(msg)
    from bleak import BleakClient
    q: asyncio.Queue = asyncio.Queue()
    async with BleakClient(address, timeout=20) as c:
        info = json.loads(await c.read_gatt_char(proto.INFO_UUID))
        if not info.get("setup", True):
            raise RuntimeError(f"{info.get('host', 'Johnny')} is on Wi-Fi now ({(info.get('wifi') or {}).get('ssid')}): use Scan network to connect to it")
        await c.start_notify(proto.STATUS_UUID, lambda _, data: q.put_nowait(json.loads(bytes(data))))
        blob = proto.seal(base64.b64decode(info["pub"]), ssid, psk)
        size = max(19, min(180, (c.mtu_size or 23) - 3) - 1)
        for part in proto.chunks(blob, size):
            await c.write_gatt_char(proto.WIFI_UUID, part, response=True)
        loop = asyncio.get_running_loop(); end = loop.time() + timeout
        while True:
            try:
                st = await asyncio.wait_for(q.get(), max(0.1, end - loop.time()))
            except asyncio.TimeoutError:
                raise RuntimeError(f"no answer from {info.get('host', 'Johnny')} within {timeout:.0f} s") from None
            if on_status:
                await on_status(st)
            if st.get("state") in ("connected", "failed"):
                return {**st, "host": info.get("host"), "port": info.get("port", 8765)}
