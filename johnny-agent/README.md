# johnny-agent: the Pi-side server for Johnny Studio

> **Part of the [johnny](../README.md) monorepo.** A small Python program that runs on Johnny's Raspberry Pi and
> gives [johnny-studio](../johnny-studio/) direct access to the hardware: it streams telemetry (servo position,
> load, temperature, voltage; battery; IMU) and carries out Studio's commands: move a servo, set IDs, signs,
> zero and limits, read and write servo registers, go to a pose, and play recorded gestures. It also has a
> `--mock` mode (simulated servos, battery monitor and IMU) that Studio uses on the Mac when no robot is connected.

```
Mac: Johnny Studio ── WebSocket ws://johnny.local:8765 (WiFi) ─►  Pi: johnny-agent ── FE-URT ── 18× STS3215
                   └─ newline-JSON on the dock UART (fallback) ─►        ├─ INA226 (I2C)   └─ ICM-45686 (I2C)
```

## johnny-agent vs johnny-core (and its planner port)

| | **johnny-agent** (this module) | **johnny-core** |
|---|---|---|
| Purpose | **Setup and manual control**: calibrate servos, pose the robot, record and replay gestures | **Autonomy**: the 50 Hz control loop that balances, walks and runs the RL skills, with safety guards |
| Language | Python | C++20 |
| Talks to | Johnny Studio (operator), port **8765** | its **planner port 8766**: a local LLM sends *goals* ("walk 0.5 m", "sit"); later also Studio on 8765 |
| Motion | plays joint targets exactly as sent (poses, gestures); no balance | decides joint targets itself from the IMU and the policies; refuses unsafe goals |
| Status | in use on the Pi today | runs on a mock robot; first tests on the Pi pending |

The **planner** is a part of johnny-core: a queue of high-level goals with checks (battery, posture, faults),
fed by an LLM over WebSocket 8766. The **agent** is a separate, simpler program for the operator's hands-on work.
Both drive the same servo bus, so **only one can run at a time** (stop the agent before testing johnny-core on the Pi).
johnny-core's plan ("Studio protocol v2", in [ARCHITECTURE.md](../johnny-core/ARCHITECTURE.md) §13) is to speak this
agent's protocol too, so Studio could work with johnny-core directly and the agent could retire. That needs
Praneeth's OK.

Note: Studio starts its mock agent on port 8766, the same port as johnny-core's planner; on one Mac, run only one of
them at a time.

## Install and deploy (from the Mac)
```bash
./deploy_pi.sh pi@<pi-host>                  # from johnny-agent/ on the Mac: copies it to ~/johnny-agent (keeps the Pi's robot_config.json)
ssh pi@<pi-host> 'bash ~/johnny-agent/install_pi.sh && sudo reboot'   # first time only
```
`install_pi.sh`: venv + deps (`websockets pyserial smbus2 dbus-fast cryptography`), I2C on, UART on with the serial console off
(PL011 on GPIO14/15 for the dock), hostname `johnny` (→ `ws://johnny.local:8765`), systemd service
`johnny-agent@<user>` (auto-start, auto-restart). Logs: `journalctl -u johnny-agent@$USER -f`.
It prints `/dev/serial/by-id/...` for the two FE-URT-1s and an `i2cdetect` scan — put those into `robot_config.json`.

Run by hand: `python3 johnny_agent.py` (real hardware) · `python3 johnny_agent.py --mock` (no hardware).

**Wi-Fi setup over Bluetooth** (`ble_setup.py`): a Johnny that has had no Wi-Fi for 30 s (first setup, or
its known networks are out of range) advertises a Bluetooth LE service. **Scan network** in the studio lists it as *needs Wi-Fi (Bluetooth)*;
pick it, type the SSID + password, and Johnny joins that network (NetworkManager keeps it for next boot) and the
studio connects to its new IP. The password is encrypted (X25519 + AES-GCM) so a Bluetooth sniffer cannot read it.
On Wi-Fi Johnny does not advertise and refuses networks (it is reachable over the network then).
`robot_config.json` → `"ble_setup": {"enabled": true, "offline_s": 30, "dry_run": false}` (all optional;
`dry_run` or `JOHNNY_BLE_DRY_RUN=1` never touches Wi-Fi). Needs the NetworkManager polkit rule `install_pi.sh` adds,
and a Johnny Studio.app built with `johnny-studio/scripts/build_app.sh` after this change (macOS Bluetooth permission).

### First power-up: bring-up checklist (on the Pi)
```bash
sudo systemctl stop johnny-agent@$USER          # frees the serial ports
cd ~/johnny-agent && .venv/bin/python bringup.py --full-scan
sudo systemctl start johnny-agent@$USER
```
PASS/WARN/FAIL for: each bus port opens, every configured servo answers (and no stray IDs), servo mode = position,
voltage 9–13 V, temperature, EEPROM angle limits vs the joint range, sync-read time per bus, INA226 manufacturer/die
IDs, ICM-45686 WHO_AM_I and |accel| ≈ 1 g. (`--mock` shows the format on any machine.)

### `robot_config.json` — fill these in once (or from the app: servo → Config tab)
| key | meaning |
|---|---|
| `joints[].id / bus` | servo ID and bus (`left`/`right`) for each MJCF joint. **Placeholders: 1–18 in order L leg, L arm, R leg, R arm.** |
| `joints[].sign` | +1/−1 so a positive angle turns the joint the same way as the MJCF axis. Check with the **+5°** button. |
| `joints[].zero_ticks` | raw ticks at q = 0 (2048 after "Mark zero → servo calibration") |
| `joints[].min_deg/max_deg` | enforced limits, copied from the MJCF (unlimited MJCF joints → ±180°) |
| `buses.main.port` | the FE-URT adapter's serial port (prefer `/dev/serial/by-id/...`), 1 Mbaud. All 18 servos are on this one bus |
| `ina226.shunt_ohm` | **placeholder 0.002 Ω** — set to your shunt |
| `imu.address / mount_rpy_deg` | ICM-45686 at 0x68 (0x69 if AD0 high) and how it is mounted |
| `uart` | dock link: `/dev/serial0`, 921600 baud, 10 Hz telemetry (auto-throttled to the line rate) |
| `safety` | `warn_temp_c` (overtemp warning), `lead_in_speed` (rad/s cap for the move to a gesture's first pose) |


## Protocol (agent ⇄ studio, identical over WebSocket and UART newline-JSON)
→ `{"cmd": "...", "rid": n, ...}` ← `{"type": "reply", "rid": n, "ok": true, "result": ...}`;
pushed: `hello` (config + register table), `telemetry` (20 Hz WS / ≤10 Hz UART), `event` (gesture_started/done/stopped, overtemp).
Commands: `ping get_config torque set_position set_joints read_reg read_all_regs write_reg set_zero update_joint
play_gesture stop scan`. Over UART the studio first sends `{"cmd":"hello"}`.


## Files
```
johnny_agent.py         the server (WebSocket :8765 + UART), telemetry, commands, gesture player, --mock
sts.py                  Feetech STS protocol (packets, sync read/write) and the mock servo bus
sensors.py              INA226 battery monitor and ICM-45686 IMU drivers (and mocks)
bringup.py              first power-up checklist (bus, every servo, voltage, temperature, limits, sensors)
robot_config.json       servo IDs, signs, zero ticks, limits, bus port, sensor settings (the Pi keeps its own calibrated copy)
install_pi.sh           one-time Pi setup: venv, I2C/UART, hostname, systemd service, sudo rule for power-off/reboot
ble_setup.py            Wi-Fi setup over Bluetooth LE when Johnny has no network
uart_test.py            dock UART check: loopback (TX jumpered to RX), echo + ping across the cable, selftest
johnny-agent.service    the systemd unit
requirements-pi.txt     websockets, pyserial, smbus2
deploy_pi.sh            run on the Mac: copy this folder to the Pi and restart the service
tests/test_agent.py     protocol and mock-bus tests (no hardware)
```

## Tests
```bash
python tests/test_agent.py      # STS packets, sign-magnitude, mock bus incl. a missing servo, calibration, gestures
```
