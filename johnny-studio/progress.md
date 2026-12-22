# Johnny Studio — progress log

Session: 2026-12-19, 03:00 → cutoff 07:00 IST. Plan: `plan.md`. User docs: `README.md`. Screens: `docs/screens/`.

## How to run (Mac)
```bash
cd ~/PycharmProjects/johnny-studio
.venv/bin/python johnny_studio.py            # desktop window (or open "Johnny Studio.app"; --browser for a browser tab)
# no robot? press "Mock robot" in the top bar
```

## ▶ NEXT UP (owner asked to be reminded, 2026-12-20)
1. **Map servo IDs to joints** with the new ⚙ Settings tab (Wiggle → set ID → Save), then direction, zero, limits.
   the joint on the 3D model → assigned. Walks all 17 IDs, saves the ID↔joint map to robot_config.json on the Pi.
   Until then the Pi has the placeholder map (IDs 1-18 in order), so the wrong limbs move.
2. Then per joint: direction (sign) and zero position.
3. Servo ID 12 is faulty (blinks red, jams the bus): replace; a new STS3215 ships as ID 1 → set it to 12 on the Mac.

## Done (all three requested features work end-to-end against the mock robot)
- [x] 03:05 plan.md, skeleton, venv
- [x] 03:06 MJCF exporter, FK verified vs MuJoCo (4.5e-15 m)
- [x] 03:07 Pi agent: own STS protocol, mock bus (byte level), INA226, gesture player on the Pi, WS + UART transports
- [x] 03:10 IMU → **ICM-45686** (owner correction): smbus2 driver + Mahony fusion; yaw drifts (no magnetometer)
- [x] 03:11 **Feature 1, telemetry dashboard** + joint overlay (screens 02)
- [x] 03:12 **Feature 2, servo menu**: set position / registers / mark zero (screen 03)
- [x] 03:13 **Feature 3, pose and gestures**: sliders → sim, keyframes, save/load `.gesture.json`, play on robot (screen 04)
- [x] 03:14 Desktop window (pywebview/WKWebView, loads fine) + `Johnny Studio.app` wrapper
- [x] 03:15 **Physics check** (MuJoCo, RL servo model): wave OK (3.5° tilt), deep bow → falls at 2.6 s (screen 05)
- [x] 03:17 Dock serial link tested end to end through a virtual pty pair (hello, telemetry, commands). Telemetry
      self-throttles to the UART line rate (a frame is 4.7 KB).
- [x] 03:18 Pi install (`install_pi.sh`, systemd, UART/I2C/hostname) + `scripts/deploy_pi.sh`
- [x] 03:18 Calibration tools: servo **Config** tab (ID/bus/sign/zero/limits → Pi), ±5° sign check, **Scan buses** (screen 06)
- [x] 03:19 Hardening: a missing servo no longer drops the later replies in a sync read; missing bus reported;
      overtemp events; register read in 2 chunks; `tests/test_agent.py` (packet bytes vs Feetech manual, mock bus)
- [x] 03:20 Mirror L→R / R→L (signs from MJCF axes; matches RL: arm pitch mirrored −, hip/knee pitch +),
      duplicate keyframe, speed ×, **● Rec** telemetry CSV (screen 07)
- [x] 03:22 **■ STOP** button + Esc (hold) / Shift+Esc (torque off), link latency, battery % (3S),
      adaptive lead-in (first move ≤ 1 rad/s peak; same rule in agent, physics and sim preview)
- [x] 03:22 README.md, requirements.txt
- [x] 03:23 Servo popup: 20 s history chart (position, goal, current). **● Record demo**: torque off, move Johnny by
      hand, then Ramer-Douglas-Peucker (3° tolerance) turns the motion into keyframes (110 samples → 13 kf) (screen 09)
- [x] 03:23 Gesture library `scripts/make_gestures.py`: arms_down, wave, wave_both, cheer, nod_bow, squat, all
      passing the physics check. wave/cheer first failed the 4.7 rad/s check, so the arm raises were slowed to 1.4 s.
- [x] 03:24 WebKit (Safari engine = the desktop window) tested with Playwright: no console errors; layout fixes
- [x] 03:25 **Safety**: "Mirror to robot" now starts from the robot's current pose and streams only touched joints
      (before, it would snap every joint to the sliders at full speed). "Play on robot" confirmation shows the
      physics-check status. ICM-45686 mount rotation (`mount_rpy_deg`) is now applied to orientation, gyro and accel.
- [x] 03:26 Pi health in telemetry (CPU temp, WiFi dBm, load, uptime); the studio reconnects to the last robot on start
- [x] 03:26 `tests/smoke_ui.py`: 11 end-to-end UI flows against the mock robot; **11/11 pass in Chrome and WebKit**
- [x] 03:27 `agent/bringup.py`: first-power-up checklist on the Pi. It found a real bug: gesture/mirror targets outside
      the servo's 0..4095 travel were not clamped (negative goal). Fixed, with a test.

## Owner attention
- **Ankle-pitch range in johnny_e1.xml is −250°..+90°** (−4.36..1.57 rad), more than one servo turn. The agent clamps
  to the servo travel, but the real mechanical limits should go into robot_config.json (servo → Config tab).
- Hip-roll and arm-roll have no limit in the MJCF, so they get ±180°. Set real limits in Config once known.

## Not verified (needs the real robot)
- Real STS3215 timing: sync-read at 1 Mbaud through the FE-URT-1, 20 Hz telemetry + 50 Hz gesture writes sharing a bus
- ICM-45686 register map/byte order (driver auto-picks the byte order by |a| ≈ 1 g; check WHO_AM_I = 0xE9 in telemetry)
- INA226 shunt value; "tilt from IMU" axis mapping in the viewer (depends on the mount)
- 921600 baud on the dock's USB-serial adapter (macOS pty can't emulate custom baud; tested at 115200)

## Needs the owner (placeholders in `agent/robot_config.json`)
- servo ID ↔ joint map, bus per joint, **sign** per joint, zero ticks → do it in the app (README "Calibration walk-through")
- bus serial ports on the Pi (`/dev/serial/by-id/...`, printed by install_pi.sh)
- INA226 shunt resistance (placeholder 0.002 Ω), I2C address 0x40
- ICM-45686 I2C address (0x68 / 0x69) and its mounting rotation
- Pi username/hostname for `scripts/deploy_pi.sh` (default `pi@johnny.local`)

## Ideas next
- per-servo history plots in the popup; mDNS auto-discovery; gesture library (bow, nod, wave-both, look-around)
- per-keyframe easing / joint masks; record a gesture by demonstration (teach mode at 10 Hz → keyframes)

## 2026-12-20: first deploy to the real Pi
- Pi `praneethpi4` (praneethpi4.local, IP changes: was .66, now .69; user `pi-admin`, Debian 13, Python 3.13). SSH key from the Mac installed.
  Installed with `KEEP_HOSTNAME=1` (Pi has other projects), so use `ws://192.168.68.66:8765` or `ws://praneethpi4.local:8765`.
- Service `johnny-agent@pi-admin` runs and starts on boot. INA226 at 0x40 reads 10.69 V, but **current is negative**:
  the shunt is wired reversed (or flip the sign in the agent). ICM-45686 at 0x68, WHO_AM_I 0xE9, roll/pitch sane.
- Only one USB serial adapter present (`/dev/serial/by-id/usb-1a86_USB_Single_Serial_5D16034637-if00` = ttyACM0),
  set as bus `left` on the Pi (original config saved as robot_config.json.orig). `right` is still the placeholder.
- **No servo replies** on that adapter: IDs 0-253 at 1M/500k/250k/115200 baud. Check servo power and wiring to the adapter.
- Owner: **one** FE-URT adapter, all 18 servos on it. Config is now a single bus `main` (Pi and template).
- 03:25 Servos on the real bus: IDs 1-11, 13-18 answer. **ID 12 is faulty** (blinking red = alarm) and jammed the
  whole bus until unplugged. Fixed three agent issues found on the real robot:
  1. one 17-servo sync read lost the last replies (IDs 17/18 in 30-70% of frames): reads are now chunked by 8 (0 misses, 5 ms)
  2. a servo that stops answering is polled once a second, not every frame (it cost a timeout each read)
  3. the adapter is (re)opened whenever it appears (was: only at agent start); I2C read errors no longer drop a frame
- 03:40 Power card: battery current shown as magnitude + direction (green ▲ charging / amber ▼ discharging badge,
  coloured A/W/Wh, "Wh in/out"), graph segments coloured the same way; 30 mA dead band. INA226 sign checked on the
  robot: + = discharging, − = charger on (correct, not a wiring fault). Screens 10, 11.
- 03:55 Owner saw wrong-arm moves + dropped commands. Two causes:
  1. joint map on the Pi is still the placeholder (IDs 1-18 in order): needs the real ID per joint (calibration).
  2. bug: late replies (EEPROM writes like set_zero reply after > 20 ms) were read as the answer to the next
     command / telemetry (IndexError in the log). Fixed: replies matched to the asked ID, strays ignored, line drained
     after a timeout, EEPROM writes wait 150 ms. Regression test added. On the robot: 200 reads during telemetry,
     0 failed, 0 wrong servo.
- Battery: **3 cells, 3S1P, 21700 Li-ion** (owner correction; johnny-rl electronics.json "3S2P, 6 cells" is outdated).
  The battery % already assumed 3S, no logic change. At ~0.7 A idle, one 21700 string (~4-5 Ah) = roughly 5-7 h idle.
- 2026-12-20 10:50 Agent crash-looped after an unclean power-off overnight ("bad marshal data"): 4 corrupt .pyc caches
  on the SD card + 1 corrupt setuptools file. Removed the caches, reinstalled python3-setuptools; agent files and
  config were intact. The Pi's IP changed (.66 → .69): **use `ws://praneethpi4.local:8765`**, not the IP.
- 11:00 **Scan network** button (finds Johnny agents on the LAN in ~3 s; 1 → connect by .local name, several → dropdown)
  and **⏻ Shut down / Reboot Pi** (agent `power` cmd, sudoers rule for systemctl poweroff/reboot only; mock refuses).
  Agent hello now includes the hostname. Tested: real scan found praneethpi4, dropdown with 2 fake results, mock refusal.
- 11:40 **⚙ Settings tab** (servo popup): ID (+ **Wiggle** to see which joint a servo is, works on any ID), direction,
  zero, min/max, optional **startup °** / **rest °**; **Use current** captures the servo's position (move it by hand,
  torque off). Only changed fields are sent; angles you did not change keep their physical position when zero or
  direction change (also after Mark zero). **Startup pose / Rest pose** buttons (owner: button only, never automatic):
  smooth move (peak ≤ lead_in_speed) of the joints that have one. **follow robot** switch on the 3D view (off = MJCF pose).
  Smoke test: 14/14 in Chrome + WebKit; test servers no longer auto-connect and the test aborts unless on the mock.

## 2026-12-20 — square-pose zeros + Dock app
- Owner: the physical servo zeros are the **square pose** (strict 0°/90°); the MJCF q = 0 is the tuned balance pose,
  slightly bent from it. Measured in johnny_e1.xml: square = hip-pitch **+5°**, knee **−30°**, ankle-pitch **+25°**
  (both legs, MJCF coordinates), every other joint 0° (right leg has a 0.25° CAD wobble, ignored).
- `model_export.square_pose_deg()` computes this from the MJCF (nearest angle that squares each link to the world) →
  `square_deg` in model.json and in each joint of robot_config.json (+ mock copy).
- Agent `set_zero`: the current position becomes q = square_deg (not 0); zero_ticks still means "ticks at MJCF q = 0",
  so gestures/policies are unchanged. UI: zero tab explains it, confirm asks "is it square?", Settings has a
  "square °" field, Pose mode has a **Square pose** button. New test in tests/test_agent.py.
- smoke_ui.py guard fixed (it aborted before its own mock-connect step on a fresh server). 14/14 pass.
- `scripts/build_app.sh` → ~/Applications/Johnny Studio.app (own Dock icon, pinnable).
- Deployed to the Pi 2026-12-20 13:31 (square_deg merged into its config; zero_ticks untouched, all still 2048).
- 13:40: owner had EEPROM-calibrated all 18 servos in the square pose with the OLD agent, which also shifted every
  joint's limits by the servo's pre-calibration offset (up to 109°; e.g. L hip-pitch −199.7…−42.7). Fixed on the Pi:
  backup robot_config.before_square_fix.json; limits reset to the MJCF ranges; zero_ticks = 2048 − sign·square·4096/360
  (L/R hip-pitch 1991/2105, knees 2389, ankles 1764). set_zero no longer shifts limits (test updated). Verified in
  telemetry: joints still at 2048 ticks read their square angle (R knee −30.1°, ankles 25.0°/24.9°).

## 2026-12-22 — Wi-Fi setup over Bluetooth
- `agent/ble_setup.py`: BlueZ GATT service (dbus-fast) in the agent: INFO (host, X25519 key, current Wi-Fi), WIFI
  (sealed SSID + password, 1-byte-header chunks so no long writes are needed), STATUS (notify). Joins with
  `nmcli device wifi connect`. Setup mode = no Wi-Fi for offline_s (30 s); owner decision 2026-12-22: Bluetooth is
  ONLY for first setup / no Wi-Fi (no window after boot). On Wi-Fi it does not advertise and refuses writes. Never logs the password. `--no-ble`; skipped with `--mock`.
- Studio: `studio/ble_client.py` (bleak). Scan network searches LAN + Bluetooth together; a Bluetooth Johnny opens a
  Wi-Fi form; on success the studio connects to `ws://<new ip>:8765`. Slow studio commands (discover, ble_wifi) now
  run as tasks so they do not block the UI's other commands.
- install_pi.sh: polkit rule so the agent user may add/activate NetworkManager connections; bluez + network-manager;
  service no longer waits for network-online (no Wi-Fi is exactly when Bluetooth setup is needed).
  deploy_pi.sh now pip-installs requirements-pi.txt. build_app.sh: NSBluetoothAlwaysUsageDescription (without it
  macOS kills the app on the first Bluetooth call; the studio refuses to scan instead of crashing).
- Tests: seal/unseal, tamper + wrong-key rejection, chunking, setup-mode refusal, dry-run join (tests/test_agent.py).

