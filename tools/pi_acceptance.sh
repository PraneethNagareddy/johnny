#!/usr/bin/env bash
# M2 acceptance run on the Pi (PLAN.md M2). MONITOR ONLY: no torque is enabled, no goal is written except
# bus-bench's "goal = present position" (harmless). Stop johnny-agent first: sudo systemctl stop johnny-agent
#   tools/pi_acceptance.sh [--minutes 10] [--port /dev/ttyACM0] [--config ~/johnny-agent/robot_config.json]
#                          [--collision <bundle>/johnny_collision.xml] [--kinematics <exports>/kinematics/kinematics.json]
# Writes logs to acceptance-<date>/ and prints the numbers to compare with PLAN.md M2.
set -euo pipefail
MIN=10; PORT=/dev/ttyACM0; CONFIG="$HOME/johnny-agent/robot_config.json"; COLL=""; KIN=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --minutes) MIN="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --collision) COLL="$2"; shift 2 ;;
    --kinematics) KIN="$2"; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
cd "$(dirname "$0")/.."
B=./build
OUT="acceptance-$(date +%Y%m%d-%H%M)"
mkdir -p "$OUT"
if systemctl is-active --quiet johnny-agent 2>/dev/null; then
  echo "johnny-agent owns the bus: sudo systemctl stop johnny-agent"; exit 1
fi
echo "== 1. unit tests (aarch64)"
"$B/johnny-tests" 2>&1 | tee "$OUT/tests.log" | grep -E "PASSED|FAILED" || true
echo "== 2. bus bench: 1000 cycles, 17 servos (12 excluded), slow read"
"$B/johnny-bus-bench" --port "$PORT" --ids 1-18 --exclude 12 --cycles 1000 --slow 2>&1 | tee "$OUT/bus_bench.log" | tail -15
echo "== 3. RT loop: ${MIN} min monitor (no torque)"
EXTRA=()
[[ -n "$COLL" ]] && EXTRA+=(--collision-model "$COLL")
[[ -n "$KIN" ]] && EXTRA+=(--kinematics "$KIN")
"$B/johnny-core" --config "$CONFIG" --rt-config config/rt_loop.json --seconds $((MIN * 60)) "${EXTRA[@]}" \
  > "$OUT/core.log" 2>&1 || true
grep -E "^RT loop:.*tick mean|^loop:|^bus:|overruns|calibrat|zero_ticks" "$OUT/core.log" | tail -20
echo "== 4. IMU at rest (tilt / yaw drift): first and last status lines"
grep -E "^\[tick" "$OUT/core.log" | sed -n '2p;$p'
echo
echo "Compare with PLAN.md M2: tick p99 < 8 ms, period p99 jitter < 1 ms, 0 overruns, missing replies < 0.1 %,"
echo "tilt < 3 deg standing, yaw drift < 2 deg/min. Logs: $OUT/"
