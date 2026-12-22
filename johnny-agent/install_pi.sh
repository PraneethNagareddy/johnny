#!/bin/bash
# Run ON the Raspberry Pi, from ~/johnny-agent:   bash install_pi.sh
# - python venv + deps, I2C on, UART on (serial console off) for the dock link, user in dialout/i2c groups
# - hostname "johnny" (-> ws://johnny.local:8765 via avahi/mDNS), systemd service johnny-agent@$USER
set -euo pipefail
cd "$(dirname "$0")"
sudo apt-get update -qq
sudo apt-get install -y -qq python3-venv python3-pip avahi-daemon i2c-tools bluez network-manager
python3 -m venv .venv
.venv/bin/pip install -q -r requirements-pi.txt
sudo usermod -aG dialout,i2c "$USER"
if command -v raspi-config >/dev/null; then
  sudo raspi-config nonint do_i2c 0          # enable I2C
  sudo raspi-config nonint do_serial_cons 1  # no login console on the UART
  sudo raspi-config nonint do_serial_hw 0    # but keep the UART hardware on (/dev/serial0)
fi
# Pi 4: put the good PL011 UART on GPIO14/15 (Bluetooth moves to the mini-UART) for a stable 921600 baud dock link
CFG=/boot/firmware/config.txt; [ -f $CFG ] || CFG=/boot/config.txt
grep -q '^dtoverlay=miniuart-bt' $CFG || echo 'dtoverlay=miniuart-bt' | sudo tee -a $CFG >/dev/null
grep -q '^enable_uart=1' $CFG || echo 'enable_uart=1' | sudo tee -a $CFG >/dev/null
if [ "$(hostname)" != "johnny" ] && [ "${KEEP_HOSTNAME:-0}" != "1" ]; then
  sudo hostnamectl set-hostname johnny && sudo sed -i "s/127.0.1.1.*/127.0.1.1\tjohnny/" /etc/hosts
fi
# let the agent shut down / reboot the Pi from the studio (and nothing else as root)
echo "$USER ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff, /usr/bin/systemctl reboot" | sudo tee /etc/sudoers.d/johnny-agent >/dev/null
sudo chmod 440 /etc/sudoers.d/johnny-agent && sudo visudo -cf /etc/sudoers.d/johnny-agent >/dev/null
# Wi-Fi setup over Bluetooth (ble_setup.py): the agent may add/activate NetworkManager Wi-Fi profiles (nothing else)
sudo tee /etc/polkit-1/rules.d/50-johnny-agent-wifi.rules >/dev/null <<RULES
// johnny-agent ($USER) joins the Wi-Fi network the studio sends over Bluetooth
polkit.addRule(function(action, subject) {
  if (subject.user == "$USER" && (action.id == "org.freedesktop.NetworkManager.network-control" ||
      action.id == "org.freedesktop.NetworkManager.settings.modify.system" ||
      action.id == "org.freedesktop.NetworkManager.wifi.scan")) {
    return polkit.Result.YES;
  }
});
RULES
sudo systemctl enable --now bluetooth 2>/dev/null || true
sudo cp johnny-agent.service /etc/systemd/system/johnny-agent@.service
sudo systemctl daemon-reload
sudo systemctl enable --now "johnny-agent@$USER"
echo
echo "Servo adapters seen (use this stable path in robot_config.json -> buses.main.port):"
ls -l /dev/serial/by-id/ 2>/dev/null || echo "  none plugged in"
echo "I2C devices (INA226 ~0x40, ICM-45686 0x68/0x69):"; sudo i2cdetect -y 1 || true
echo "Done. Reboot once for UART/I2C changes:  sudo reboot     Logs:  journalctl -u johnny-agent@$USER -f"
