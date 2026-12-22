#!/bin/bash
# From the Mac: copy johnny-agent/ to the Pi and restart the service.   ./deploy_pi.sh [user@host]
# robot_config.json on the Pi is NOT overwritten (it holds the calibration) unless FORCE_CONFIG=1.
set -euo pipefail
HOST="${1:-pi@johnny.local}"
cd "$(dirname "$0")"
EXCL=(--exclude .venv --exclude __pycache__ --exclude '*.tmp' --exclude tests --exclude deploy_pi.sh --exclude README.md)
[ "${FORCE_CONFIG:-0}" = "1" ] || EXCL+=(--exclude robot_config.json)
ssh "$HOST" 'mkdir -p ~/johnny-agent'
ssh "$HOST" 'test -f ~/johnny-agent/robot_config.json' || scp robot_config.json "$HOST:johnny-agent/"
rsync -av "${EXCL[@]}" ./ "$HOST:johnny-agent/"
# new Python deps (quick no-op when nothing changed)
ssh "$HOST" '~/johnny-agent/.venv/bin/pip install -q -r ~/johnny-agent/requirements-pi.txt'
# add square_deg (MJCF angle of each joint's square pose = servo zero) where the Pi's config has none; nothing else changes
python3 -c 'import json,sys; print(json.dumps({j["name"]: j.get("square_deg", 0.0) for j in json.load(open("robot_config.json"))["joints"]}))' \
  | ssh "$HOST" 'python3 -c "
import json, sys
sq = json.load(sys.stdin); p = \"johnny-agent/robot_config.json\"; c = json.load(open(p)); n = 0
for j in c[\"joints\"]:
    if \"square_deg\" not in j and j[\"name\"] in sq: j[\"square_deg\"] = sq[j[\"name\"]]; n += 1
json.dump(c, open(p, \"w\"), indent=2); print(f\"square_deg added to {n} joints\")
"'
ssh "$HOST" 'U=$(whoami); if systemctl list-unit-files | grep -q johnny-agent@; then sudo systemctl restart johnny-agent@$U && echo restarted; else echo "first time: ssh in and run: bash ~/johnny-agent/install_pi.sh"; fi'
