# Johnny Studio — progress log

Session: 2026-12-19, 03:00 → cutoff 07:00 IST. Plan: `plan.md`.

## How to run (Mac)
```bash
cd ~/PycharmProjects/johnny-studio
.venv/bin/python studio/server.py          # then open http://127.0.0.1:8710  (desktop window: see below)
# no robot? press "Mock robot" in the top bar (starts agent/johnny_agent.py --mock on :8766)
```

## Done
- [x] 03:05 plan.md, project skeleton, venv (`.venv`: mujoco 4.2, aiohttp, websockets, pyserial, pywebview, playwright)
- [x] 03:06 `studio/model_export.py`: MJCF → `studio/cache/model.json` + `meshes.bin` (71 meshes, 41 MB). FK re-implemented
      and checked against MuJoCo: max error 4.5e-15 m. The JS FK in `main.js` is the same algorithm.
- [x] 03:07 Pi agent `agent/`: own Feetech STS protocol (`sts.py`: ping/read/write/sync-read/sync-write, full STS3215
      register table, sign-magnitude encoding), byte-level mock bus, INA226 driver, gesture player (min-jerk @ 50 Hz,
      runs on the Pi), WebSocket + UART (dock) transports, commands: torque, set_position, set_joints, read/write regs,
      set_zero (servo-EEPROM calibration or software zero), update_joint, play_gesture, stop, scan.
      Smoke-tested every command over WS against the mock.
- [x] 03:20 IMU corrected by owner → **ICM-45686** (6-axis). Driver over I2C (smbus2) + Mahony fusion thread @ ~200 Hz;
      yaw drifts (no magnetometer). Byte order auto-picked from |accel| ≈ 1 g.
- [x] 03:30 Studio server (`studio/server.py`, aiohttp): serves UI + model, one robot link (ws:// or serial:/dev/...@baud)
      with auto-retry, gesture files in `gestures/`, starts a mock robot on demand.
- [x] 03:35 **Milestone: telemetry dashboard** — 3D model from MJCF, per-joint labels + coloured markers (temperature /
      load / current / tracking error), power card + sparkline, IMU card, 18-servo table. Screenshot `docs/screens/02_telemetry.png`.

## Next
- servo popup check (set position / registers / zero) → screenshot
- pose & gesture editor check → screenshot
- desktop window (pywebview), Pi install (systemd), README

## Needs the owner (placeholders in `agent/robot_config.json`)
- servo ID ↔ joint map (currently IDs 1–18 in order L leg, L arm, R leg, R arm), bus per joint, **sign** per joint, zero ticks
- bus serial ports on the Pi (`/dev/ttyUSB0/1`, better `/dev/serial/by-id/...`)
- INA226 shunt resistance (placeholder 0.002 Ω) and I2C address (0x40)
- ICM-45686 I2C address (0x68 / 0x69) and its mounting rotation
- Pi hostname (default target `ws://johnny.local:8765`)
