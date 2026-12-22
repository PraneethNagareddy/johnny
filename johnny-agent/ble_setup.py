"""Wi-Fi setup over Bluetooth LE: Johnny advertises a GATT service, the studio sends it an SSID + password.

    studio (Mac, bleak)                        johnny-agent (Pi, BlueZ over D-Bus)
    scan for SERVICE_UUID       <-- adv --     "Johnny <host>", only while in setup mode (below)
    read INFO                   <-------       {"v", "host", "pub": X25519 key, "wifi": {"ssid", "ip"}}
    write WIFI (chunks)         ------->       sealed {"ssid", "psk"}  -> nmcli device wifi connect
    notify STATUS               <-------       {"state": connecting|connected|failed, "ssid", "ip", "error"}

The password is sealed with an ephemeral X25519 key exchange + AES-GCM (key from HKDF-SHA256), so a passive
BLE sniffer does not see it. There is no PIN: what keeps strangers out is that the service only takes a network
while Johnny is in setup mode, i.e. it has had no Wi-Fi for `offline_s` (robot_config.json -> ble_setup, default
30 s, time for NetworkManager to rejoin a known network after boot or a router blip). With Wi-Fi it does not
advertise and refuses writes: it is reachable over the network then, so nothing is needed over Bluetooth.

This module is also imported by the studio (protocol half only: seal / chunks); dbus_fast is imported lazily.
"""
import asyncio
import base64
import json
import logging
import os
import re
import socket
import time

log = logging.getLogger("ble-setup")

SERVICE_UUID = "6a6f686e-6e79-4c00-8000-000000000000"   # "johnny"
INFO_UUID = "6a6f686e-6e79-4c00-8000-000000000001"
WIFI_UUID = "6a6f686e-6e79-4c00-8000-000000000002"
STATUS_UUID = "6a6f686e-6e79-4c00-8000-000000000003"
HKDF_INFO = b"johnny-wifi-v1"
LAST = 0x80          # chunk header: bit 7 = last chunk, bits 0-6 = chunk index
MAX_BLOB = 1024


# ------------------------------------------------------------------------------------- protocol (both sides)
def _key(priv, peer_pub: bytes) -> bytes:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    shared = priv.exchange(X25519PublicKey.from_public_bytes(peer_pub))
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=HKDF_INFO).derive(shared)


def new_keypair():
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
    priv = X25519PrivateKey.generate()
    return priv, priv.public_key().public_bytes_raw()


def seal(server_pub: bytes, ssid: str, psk: str) -> bytes:
    """Studio side: ephemeral public key (32) + nonce (12) + AES-GCM(json {ssid, psk}), bound to the Pi's key."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    priv, pub = new_keypair()
    nonce = os.urandom(12)
    ct = AESGCM(_key(priv, server_pub)).encrypt(nonce, json.dumps({"ssid": ssid, "psk": psk}).encode(), server_pub)
    return pub + nonce + ct


def unseal(priv, server_pub: bytes, blob: bytes) -> dict:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    if len(blob) < 32 + 12 + 16:
        raise ValueError("sealed message too short")
    msg = json.loads(AESGCM(_key(priv, blob[:32])).decrypt(blob[32:44], blob[44:], server_pub))
    return check_network(msg.get("ssid"), msg.get("psk", ""))


def check_network(ssid, psk) -> dict:
    if not isinstance(ssid, str) or not 1 <= len(ssid.encode()) <= 32:
        raise ValueError("SSID must be 1-32 bytes")
    if not isinstance(psk, str) or not (psk == "" or 8 <= len(psk) <= 63):
        raise ValueError("password must be 8-63 characters (or empty for an open network)")
    return {"ssid": ssid, "psk": psk}


def chunks(blob: bytes, size: int) -> list[bytes]:
    """Split for GATT writes of at most size + 1 bytes (1 header byte), so no long-write support is needed."""
    parts = [blob[i:i + size] for i in range(0, len(blob), size)] or [b""]
    if len(parts) > 0x7f:
        raise ValueError("message too long")
    return [bytes([i | (LAST if i == len(parts) - 1 else 0)]) + p for i, p in enumerate(parts)]


class Reassembler:
    def __init__(self):
        self.buf, self.next = bytearray(), 0

    def feed(self, chunk: bytes):
        """Returns the whole message after its last chunk, else None. Chunk 0 always starts a new message."""
        if not chunk:
            raise ValueError("empty chunk")
        idx = chunk[0] & 0x7f
        if idx == 0:
            self.buf, self.next = bytearray(), 0
        if idx != self.next:
            self.buf, self.next = bytearray(), 0
            raise ValueError(f"chunk {idx} out of order")
        self.buf += chunk[1:]
        self.next += 1
        if len(self.buf) > MAX_BLOB:
            self.buf, self.next = bytearray(), 0
            raise ValueError("message too long")
        if chunk[0] & LAST:
            out, self.buf, self.next = bytes(self.buf), bytearray(), 0
            return out
        return None


# ------------------------------------------------------------------------------------- Wi-Fi (NetworkManager)
def _nm_fields(line: str) -> list[str]:
    """nmcli -t output: ':' separates fields, '\\:' and '\\\\' are escaped."""
    return [re.sub(r"\\(.)", r"\1", f) for f in re.split(r"(?<!\\):", line)]


async def _run(*argv, timeout=60.0) -> tuple[int, str, str]:
    p = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(p.communicate(), timeout)
    except asyncio.TimeoutError:
        p.kill(); await p.wait()
        return -1, "", "timed out"
    return p.returncode, out.decode(errors="replace").strip(), err.decode(errors="replace").strip()


async def wifi_state() -> dict:
    """{"ssid": the connected network or None, "ip": its IPv4 address or None}."""
    rc, out, _ = await _run("nmcli", "-t", "-f", "DEVICE,TYPE,STATE", "device", timeout=10)
    dev = next((f[0] for f in map(_nm_fields, out.splitlines()) if len(f) >= 3 and f[1] == "wifi"
                and f[2] == "connected"), None) if rc == 0 else None
    if not dev:
        return {"ssid": None, "ip": None}
    _, out, _ = await _run("nmcli", "-t", "-f", "ACTIVE,SSID", "device", "wifi", "list", "ifname", dev,
                           "--rescan", "no", timeout=10)
    ssid = next((f[1] for f in map(_nm_fields, out.splitlines()) if len(f) >= 2 and f[0] == "yes"), None)
    _, out, _ = await _run("nmcli", "-g", "IP4.ADDRESS", "device", "show", dev, timeout=10)
    ip = out.split("|")[0].split("/")[0].strip() or None
    return {"ssid": ssid, "ip": ip}


async def wifi_connect(ssid: str, psk: str, dry_run=False) -> dict:
    """Join `ssid`. NetworkManager keeps the profile (autoconnect), so Johnny rejoins it after a reboot. If it
    fails, NetworkManager falls back to the network it was on. The password is never logged."""
    if dry_run:
        log.info("dry run: would join %r", ssid)
        await asyncio.sleep(1)
        return {"state": "connected", "ssid": ssid, "ip": "192.0.2.1", "dry_run": True}
    argv = ["nmcli", "--wait", "45", "device", "wifi", "connect", ssid]
    if psk:
        argv += ["password", psk]
    rc, out, err = await _run(*argv, timeout=60)
    if rc != 0:
        msg = (err or out).removeprefix("Error: ").strip() or f"nmcli exit {rc}"
        if "Secrets were required" in msg or "802-11-wireless-security.psk" in msg:
            msg = "wrong Wi-Fi password"
        elif "No network with SSID" in msg:
            msg = f"no network called {ssid!r} in range"
        elif "Not authorized" in msg or "Insufficient privileges" in msg:
            msg = "the agent may not change Wi-Fi: run install_pi.sh again (it adds the NetworkManager rule)"
        log.warning("joining %r failed: %s", ssid, msg)
        return {"state": "failed", "ssid": ssid, "error": msg}
    for _ in range(20):  # DHCP can take a moment after nmcli returns
        st = await wifi_state()
        if st["ip"]:
            break
        await asyncio.sleep(0.5)
    log.info("joined %r, ip %s", ssid, st["ip"])
    return {"state": "connected", "ssid": ssid, "ip": st["ip"]}


# ------------------------------------------------------------------------------------- GATT server (BlueZ)
class BleSetup:
    """Owns the BlueZ GATT application + advertisement. run() never raises: without Bluetooth it just logs."""

    def __init__(self, cfg: dict | None = None, ws_port=8765):
        cfg = cfg or {}
        self.enabled = cfg.get("enabled", True)
        self.offline_s = float(cfg.get("offline_s", 30))
        self.dry_run = bool(cfg.get("dry_run", False)) or os.environ.get("JOHNNY_BLE_DRY_RUN") == "1"
        self.ws_port = ws_port
        self.host = socket.gethostname()
        self.offline_since = time.monotonic()  # no Wi-Fi since (until the first check says otherwise)
        self.priv, self.pub = new_keypair()
        self.wifi = {"ssid": None, "ip": None}
        self.status = {"state": "idle"}
        self.busy = False
        self.rx = Reassembler()
        self.advertising = False

    def setup_mode(self) -> bool:
        if self.dry_run:  # never touches Wi-Fi, so it may advertise while online: end-to-end test of the Bluetooth path
            return True
        return self.busy or (not self.wifi.get("ssid") and time.monotonic() - self.offline_since >= self.offline_s)

    def info(self) -> bytes:
        return json.dumps({"v": 1, "host": self.host, "port": self.ws_port, "pub": base64.b64encode(self.pub).decode(),
                           "wifi": self.wifi, "setup": self.setup_mode()}, separators=(",", ":")).encode()

    def on_write(self, chunk: bytes, notify) -> None:
        """A WIFI chunk from the studio. `notify(dict)` pushes a STATUS update."""
        if not self.setup_mode():
            raise PermissionError(f"Johnny is on Wi-Fi ({self.wifi.get('ssid')}): connect to it over the network instead")
        if self.busy:
            raise PermissionError("already joining a network")
        blob = self.rx.feed(chunk)
        if blob is None:
            return
        net = unseal(self.priv, self.pub, blob)  # raises on a bad key / tampering
        self.busy = True
        self.status = {"state": "connecting", "ssid": net["ssid"]}
        notify(self.status)
        asyncio.get_running_loop().create_task(self._join(net, notify))

    async def _join(self, net, notify):
        try:
            self.status = await wifi_connect(net["ssid"], net["psk"], self.dry_run)
        except Exception as e:
            self.status = {"state": "failed", "ssid": net["ssid"], "error": f"{type(e).__name__}: {e}"}
        finally:
            self.busy = False
        if self.status["state"] == "connected" and not self.dry_run:
            self.wifi = {"ssid": self.status["ssid"], "ip": self.status["ip"]}
        notify(self.status)

    async def run(self):
        if not self.enabled:
            log.info("Bluetooth Wi-Fi setup disabled in robot_config.json")
            return
        try:
            await self._run()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # no BlueZ / no adapter / dbus_fast missing: the robot still works without it
            log.warning("Bluetooth Wi-Fi setup unavailable: %s: %s", type(e).__name__, e)

    async def _run(self):
        from dbus_fast import BusType, Message, MessageType, Variant
        from dbus_fast.aio import MessageBus
        from dbus_fast.service import PropertyAccess, ServiceInterface, dbus_method, dbus_property
        from dbus_fast.errors import DBusError

        setup = self
        app_path, svc_path, adv_path = "/johnny", "/johnny/service0", "/johnny/adv0"

        def err(e):
            name = "org.bluez.Error.NotPermitted" if isinstance(e, PermissionError) else "org.bluez.Error.Failed"
            return DBusError(name, str(e))

        class Service(ServiceInterface):
            def __init__(self):
                super().__init__("org.bluez.GattService1")

            @dbus_property(access=PropertyAccess.READ)
            def UUID(self) -> "s":
                return SERVICE_UUID

            @dbus_property(access=PropertyAccess.READ)
            def Primary(self) -> "b":
                return True

        class Char(ServiceInterface):
            def __init__(self, path, uuid, flags, read=None, write=None):
                super().__init__("org.bluez.GattCharacteristic1")
                self.path, self.uuid, self.flags, self.read, self.write = path, uuid, flags, read, write
                self.value = b""

            @dbus_property(access=PropertyAccess.READ)
            def UUID(self) -> "s":
                return self.uuid

            @dbus_property(access=PropertyAccess.READ)
            def Service(self) -> "o":
                return svc_path

            @dbus_property(access=PropertyAccess.READ)
            def Flags(self) -> "as":
                return self.flags

            @dbus_property(access=PropertyAccess.READ)
            def Value(self) -> "ay":
                return self.value

            @dbus_method()
            def ReadValue(self, options: "a{sv}") -> "ay":
                if self.read:
                    self.value = self.read()
                off = options.get("offset").value if "offset" in options else 0
                return self.value[off:]

            @dbus_method()
            def WriteValue(self, value: "ay", options: "a{sv}"):
                if not self.write:
                    raise DBusError("org.bluez.Error.NotSupported", "not writable")
                try:
                    self.write(bytes(value))
                except Exception as e:
                    log.warning("Wi-Fi setup write refused: %s", e)
                    raise err(e)

            @dbus_method()
            def StartNotify(self):
                pass

            @dbus_method()
            def StopNotify(self):
                pass

            def push(self, value: bytes):
                self.value = value
                self.emit_properties_changed({"Value": value})

        class Advert(ServiceInterface):
            def __init__(self, local_name):
                super().__init__("org.bluez.LEAdvertisement1")
                self.local_name = local_name  # not self.name: ServiceInterface uses that for the interface name

            @dbus_property(access=PropertyAccess.READ)
            def Type(self) -> "s":
                return "peripheral"

            @dbus_property(access=PropertyAccess.READ)
            def ServiceUUIDs(self) -> "as":
                return [SERVICE_UUID]

            @dbus_property(access=PropertyAccess.READ)
            def LocalName(self) -> "s":
                return self.local_name

            @dbus_method()
            def Release(self):
                log.info("advertisement released by BlueZ")

        bus = await MessageBus(bus_type=BusType.SYSTEM).connect()
        reply = await bus.call(Message(destination="org.bluez", path="/", member="GetManagedObjects",
                                       interface="org.freedesktop.DBus.ObjectManager"))
        if reply.message_type == MessageType.ERROR:
            raise RuntimeError(f"BlueZ: {reply.error_name} {reply.body}")
        adapter = next((p for p, ifs in sorted(reply.body[0].items())
                        if "org.bluez.GattManager1" in ifs and "org.bluez.LEAdvertisingManager1" in ifs), None)
        if not adapter:
            raise RuntimeError("no Bluetooth LE adapter")

        status_char = Char(svc_path + "/char2", STATUS_UUID, ["read", "notify"],
                           read=lambda: json.dumps(setup.status).encode())

        def notify(st):
            status_char.push(json.dumps(st, separators=(",", ":")).encode())

        bus.export(svc_path, Service())
        bus.export(svc_path + "/char0", Char(svc_path + "/char0", INFO_UUID, ["read"], read=setup.info))
        bus.export(svc_path + "/char1", Char(svc_path + "/char1", WIFI_UUID, ["write"],
                                             write=lambda b: setup.on_write(b, notify)))
        bus.export(svc_path + "/char2", status_char)

        async def call(iface, member, sig, body):
            r = await bus.call(Message(destination="org.bluez", path=adapter, interface=iface, member=member,
                                       signature=sig, body=body))
            if r.message_type == MessageType.ERROR:
                raise RuntimeError(f"{member}: {r.error_name} {' '.join(map(str, r.body))}")

        await call("org.bluez.GattManager1", "RegisterApplication", "oa{sv}", [app_path, {}])
        log.info("Bluetooth Wi-Fi setup service on %s%s", adapter, " (DRY RUN: never changes Wi-Fi)" if self.dry_run else "")

        advert = None
        try:
            while True:
                if not self.busy:
                    was_online, self.wifi = bool(self.wifi.get("ssid")), await wifi_state()
                    if was_online and not self.wifi["ssid"]:
                        self.offline_since = time.monotonic()
                want = self.setup_mode()
                if want and not self.advertising:
                    for name in (f"Johnny {self.host}", "Johnny"):  # a long name may not fit in 31 bytes
                        try:
                            if advert is None or advert.local_name != name:
                                if advert is not None:
                                    bus.unexport(adv_path)
                                advert = Advert(name); bus.export(adv_path, advert)
                            await call("org.bluez.LEAdvertisingManager1", "RegisterAdvertisement", "oa{sv}",
                                       [adv_path, {}])
                            self.advertising = True
                            log.info("advertising as %r for Wi-Fi setup (%s)", name, "dry run" if self.dry_run
                                     else f"no Wi-Fi for {self.offline_s:.0f} s")
                            break
                        except RuntimeError as e:
                            log.info("advertisement %r refused: %s", name, e)
                elif not want and self.advertising:
                    await call("org.bluez.LEAdvertisingManager1", "UnregisterAdvertisement", "o", [adv_path])
                    self.advertising = False
                    log.info("on Wi-Fi %r: stopped advertising", self.wifi["ssid"])
                await asyncio.sleep(5)
        finally:
            bus.disconnect()
