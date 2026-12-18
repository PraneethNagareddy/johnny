#!/bin/bash
# From the Mac: copy agent/ to the Pi and restart the service.   scripts/deploy_pi.sh [user@host]
# robot_config.json on the Pi is NOT overwritten (it holds the calibration) unless FORCE_CONFIG=1.
set -euo pipefail
HOST="${1:-pi@johnny.local}"
cd "$(dirname "$0")/../agent"
EXCL=(--exclude .venv --exclude __pycache__ --exclude '*.tmp')
[ "${FORCE_CONFIG:-0}" = "1" ] || EXCL+=(--exclude robot_config.json)
ssh "$HOST" 'mkdir -p ~/johnny-agent'
ssh "$HOST" 'test -f ~/johnny-agent/robot_config.json' || scp robot_config.json "$HOST:johnny-agent/"
rsync -av "${EXCL[@]}" ./ "$HOST:johnny-agent/"
ssh "$HOST" 'U=$(whoami); if systemctl list-unit-files | grep -q johnny-agent@; then sudo systemctl restart johnny-agent@$U && echo restarted; else echo "first time: ssh in and run: bash ~/johnny-agent/install_pi.sh"; fi'
