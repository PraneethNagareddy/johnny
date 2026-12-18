# Johnny Studio — progress log

Session: 2026-12-19, 03:00 → cutoff 07:00 IST. Plan: `plan.md`. User docs: `README.md`. Screens: `docs/screens/`.

## How to run (Mac)
```bash
cd ~/PycharmProjects/johnny-studio
.venv/bin/python johnny_studio.py            # desktop window (or open "Johnny Studio.app"; --browser for a browser tab)
# no robot? press "Mock robot" in the top bar
```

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
