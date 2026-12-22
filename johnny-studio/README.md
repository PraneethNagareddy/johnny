# Johnny Studio

> **Part of the [johnny](../README.md) monorepo.** This module is the **operator's desktop app** (runs on the Mac):
> a 3D view of Johnny with live telemetry, per-servo control and setup (IDs, direction, zero, limits), poses, and
> gesture recording and replay. It talks to [johnny-agent](../johnny-agent/) on the robot's Pi. The robot model it shows is [johnny-design](../johnny-design/)
> (`~/urdf/with-electronics/...` below is `../johnny-design/mjcf` in this repo).

Desktop app for Johnny (18× STS3215, INA226, ICM-45686, Raspberry Pi 4B): live telemetry on the 3D model,
per-servo control, and gesture authoring that replays on the real robot — **over WiFi**, with the dock UART as fallback.

![telemetry](docs/screens/02_telemetry.png)

```
 Mac Studio: Johnny Studio  ── WebSocket over WiFi (ws://johnny.local:8765) ──►  Pi: johnny-agent ── 1× FE-URT ── 18 servos
   (window + server + MuJoCo) ── or dock serial (serial:/dev/tty.usb…@921600) ─►      ├─ INA226 (I2C)   └─ ICM-45686 (I2C)
```

## Quick start (Mac, no robot needed)
```bash
cd johnny-studio
.venv/bin/python johnny_studio.py          # native window      (or: open "Johnny Studio.app")
.venv/bin/python johnny_studio.py --browser  # same, in your browser at http://127.0.0.1:8710
```
Press **Mock robot** (top right): a simulated Johnny (18 servos at the byte-protocol level + INA226 + IMU) starts on
this Mac, and everything below works without hardware. Its config is a separate copy (`studio/cache/mock_robot_config.json`).

First time on a new Mac: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`.

**Double-click app / Dock:** `scripts/build_app.sh` builds `Johnny Studio.app` (own launcher that embeds the framework
Python, so it gets its own Dock icon instead of "Python") and installs it to `~/Applications`. Open it from there or
Spotlight, then right-click its Dock icon → Options → Keep in Dock. Rebuild only if the project folder or Python version moves.
The MJCF is read from `~/urdf/with-electronics/johnny_with_electronics/johnny_e1.xml` (never modified) and cached
in `studio/cache/` — delete that folder after the CAD changes to re-export.

## The robot side (Raspberry Pi)
The Pi runs **[johnny-agent](../johnny-agent/)** (its own module): install, deploy, bring-up checklist, the
`robot_config.json` reference and the protocol are documented there. Studio's **Mock robot** button starts
`../johnny-agent/johnny_agent.py --mock` on this Mac.

### Calibration walk-through (first power-up)
1. Support Johnny. Connect. **Scan buses** → every ID should show on the expected bus.
2. For each joint: click it → **Config**: set ID/bus. **Set position → +5°**: if the real joint turns opposite to
   the 3D one, set sign −1 and save.
3. Pose the robot in the MJCF zero pose (T-pose, legs straight) with torque off, then for each joint
   **Mark zero → servo calibration** (STS3215 stores the offset in EEPROM: present position becomes 2048).

## Features
**Telemetry** — per servo: position, goal, speed, load %, current, voltage, temperature, error bits; INA226 V/A/W/Wh
+ battery estimate (3S1P: 3× 21700 Li-ion in series); ICM-45686 roll/pitch/yaw (Mahony fusion on the Pi — yaw drifts, no magnetometer), gyro, accel.
Labels and markers on every joint of the 3D model, coloured by temperature / load / current / tracking error.
**● Rec** saves telemetry to `recordings/*.csv`. Overtemp events pop up.

**Top bar** — **Scan network** finds Johnny agents on this WiFi (probes port 8765 on every address of the Mac's
network, ≤ 1024 addresses, ~3 s; only replies with a `johnny-agent` hello count). One found → connects, using the
Pi's `.local` name (the IP changes with DHCP); several → a dropdown to pick from. **⏻** → *Shut down Pi* / *Reboot Pi*
(clean power-off so the SD card is not corrupted; refused by the mock agent). Needs the sudoers rule `install_pi.sh` adds.

**Click a servo** (in 3D, on its label, or in the table):
- *Set position* — degrees (slider) or raw ticks, speed, acceleration, torque on/off, ±5° nudge
- *Registers* — the full STS3215 memory table: read all, write any (EEPROM unlock/lock automatic; ID/baud guarded)
- *Mark zero* — servo EEPROM calibration (recommended) or software zero in robot_config.json
- *Config* — ID, bus, sign, zero, limits → saved on the Pi

**Pose & Gestures** — 18 sliders (MJCF limits) drive the sim model live; *Mirror to robot* streams the pose (20 Hz);
*Teach* (torque off, pose by hand, *From robot*); *Mirror L→R / R→L* (mirror signs derived from the MJCF axes);
a robot ghost shows the real pose. Keyframes with per-step durations, duplicate, loops, speed ×.
- **▶ Play in sim** — kinematic preview
- **⚖ Physics check** — MuJoCo with gravity, floor, 3 N·m servos (kp 17, damping 0.64): falls? tilt, foot slip,
  peak torque per joint, joints that would need > 4.7 rad/s. Replays the physics result in the viewport.
- **▶ Play on robot** — the gesture file is sent to the Pi, which interpolates (min-jerk, 50 Hz) and sync-writes
  both buses locally, so WiFi jitter never reaches the servos. The first move starts from the current pose and is
  slowed so its peak speed ≤ `lead_in_speed`.
- **■ STOP** / `Esc` holds position; `Shift+Esc` / shift-click = torque off.
- Gestures are saved as `gestures/<name>.gesture.json`:
```json
{ "format": "johnny-gesture", "version": 1, "name": "wave", "lead_in": 1.0, "loops": 1, "interp": "min-jerk",
  "units": "rad", "keyframes": [ { "t": 1.0, "q": { "left-arm-pitch": 1.4, "right-arm-pitch": -1.4 } }, ... ] }
```
`t` is seconds from the end of the lead-in; joints missing from a keyframe hold their previous value.

## Layout
```
studio/           Mac: server.py (aiohttp, robot link, gestures, recording), model_export.py (MJCF → JSON + meshes,
                  FK verified vs MuJoCo), physics.py (gesture physics check), web/ (three.js UI, vendored three r170)
johnny_studio.py  desktop window (pywebview)        Johnny Studio.app  double-clickable app (built by scripts/build_app.sh; sources in scripts/app/)
gestures/         *.gesture.json                     recordings/  telemetry CSVs
scripts/          build_app.sh, screenshot.py (headless UI screenshots), pty_pair.py (virtual dock cable for tests)
tests/            smoke_ui.py (end-to-end UI flows against the mock robot)
```

## Tests
```bash
.venv/bin/python studio/model_export.py       # re-export + FK check vs MuJoCo (prints max error, ~1e-15 m)
.venv/bin/python studio/physics.py gestures/wave.gesture.json
.venv/bin/python tests/smoke_ui.py [--webkit]  # with the server running: 11 end-to-end UI flows against the mock robot
.venv/bin/python scripts/make_gestures.py      # rebuild + physics-validate the starter gesture library
```
