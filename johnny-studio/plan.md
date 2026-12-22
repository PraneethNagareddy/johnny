# Johnny Studio — plan

Desktop app on the Mac Studio for live telemetry, per-servo control, and gesture authoring for Johnny
(18× Feetech STS3215, INA226 power monitor, ICM-45686 6-axis IMU, Raspberry Pi 4B, two FE-URT-1 servo buses).
Started 2026-12-19 03:00 IST. Separate project: nothing in `johnny-rl` is modified; the MJCF is read-only
(`~/urdf/with-electronics/johnny_with_electronics/johnny_e1.xml`).

## Link: wireless first, dock serial as fallback — same protocol on both

```
 Mac Studio                                         Johnny (Raspberry Pi 4B)
┌──────────────────────────────┐                   ┌─────────────────────────────────────┐
│ Johnny Studio (desktop window│  WebSocket/WiFi   │ johnny-agent (Python asyncio)       │
│  = pywebview WKWebView)      │  ws://johnny.local│  ├─ STS bus A  /dev/ttyUSB0 (left)  │
│  three.js UI ◄─► studio      │◄─────────:8765───►│  ├─ STS bus B  /dev/ttyUSB1 (right) │
│              server (aiohttp)│   JSON messages   │  ├─ INA226 (I2C 0x40)               │
│   - serves UI, meshes, model │                   │  ├─ ICM-45686 (I2C 0x68)               │
│   - robot link: ws OR serial │  UART via dock    │  ├─ gesture player (runs ON the Pi) │
│   - gesture files on disk    │◄─ USB-serial ────►│  └─ same protocol, newline JSON     │
└──────────────────────────────┘  /dev/tty.usb*    └─────────────────────────────────────┘
```

* **Wireless is possible and is the default.** The Pi already runs Linux + WiFi; a small agent on it owns the
  servo buses and sensors and serves a WebSocket. Telemetry for 18 servos + power + IMU at 20 Hz is ~40 KB/s — trivial on WiFi.
* **Dock fallback:** the agent can also speak the identical newline-delimited JSON protocol over the Pi's UART
  (`/dev/serial0`, 921 600 baud, telemetry auto-reduced to 10 Hz). The studio's "robot link" picks WS or serial;
  the UI does not care.
* **Gestures replay on the Pi**, not streamed from the Mac, so WiFi latency/jitter can't cause jerky motion.
  The Mac uploads the gesture file; the Pi interpolates (min-jerk) at 50 Hz and sync-writes both buses.

## Language / stack
* **Pi agent:** Python 3 (asyncio + `websockets` + `pyserial` + `smbus2`; IMU fusion (Mahony) done in the agent).
  Own Feetech STS protocol implementation (ping/read/write/sync-read/sync-write) — no vendor SDK needed.
  `--mock` mode simulates 18 servos + INA226 + IMU so everything is testable on the Mac without the robot.
* **Studio:** Python `aiohttp` server + `mujoco` (reads the MJCF once: kinematic tree + compiled meshes → JSON/binary)
  + **three.js** UI (vendored, no build step), shown in a native macOS window via `pywebview` (also works in a browser).
  Forward kinematics runs in JS from the exported tree → zero-latency slider dragging; verified against MuJoCo.

## Features (v1)
1. **Telemetry dashboard** — per servo: position (deg), target, speed, load %, current mA, voltage, temperature,
   status/error bits, comms OK. INA226: bus V, current, power, energy. IMU: roll/pitch/yaw, gyro, accel.
   **Overlay**: a label anchored at every joint in the 3D model, colour-coded by temperature/load; the model pose
   mirrors the real robot (optionally the body tilt mirrors the IMU). Sparkline charts for power.
2. **Click a servo** (click the part in 3D or the row in the table) → popup:
   a. *Set position to* (deg or raw ticks, with speed) + torque on/off
   b. *Registers* — full STS3215 memory table with names; read any / write any (EEPROM unlock/lock handled, ID/baud guarded)
   c. *Mark current position as zero* — STS calibration (write 128 to torque register → present position becomes 2048,
      stored in servo EEPROM), with confirmation.
3. **Pose & gestures** — 18 joint sliders (limits from MJCF) move the simulated model live; optional "mirror to robot";
   "teach" mode (torque off, pose Johnny by hand, capture). Keyframe timeline (time per keyframe), play in sim,
   save/load `*.gesture.json` (in `johnny-studio/gestures/`), upload & play on the robot, stop.

## Config that needs the owner (placeholders until confirmed)
* servo ID ↔ joint map, bus assignment, direction sign, zero tick per joint → `agent/robot_config.json`
* INA226 shunt resistance (placeholder 0.002 Ω), IMU mounting rotation, Pi hostname, serial port names.

## Milestones (tonight, cutoff 07:00 IST)
1. Plan + project skeleton  ✔ when progress.md says so
2. Model export (MuJoCo → JSON + mesh binary) + 3D viewer with joint sliders (FK checked vs MuJoCo) → screenshot
3. Pi agent: STS protocol, config, mock hardware, WS + serial transports, gesture player
4. Studio server: robot link (ws/serial), gesture file API → telemetry dashboard + joint overlay → screenshot
5. Servo popup (set position / registers / zero) → screenshot
6. Gesture editor (keyframes, play in sim, save, play on robot) → screenshot
7. Desktop window (pywebview), README with Pi install (systemd service), progress.md hand-off
