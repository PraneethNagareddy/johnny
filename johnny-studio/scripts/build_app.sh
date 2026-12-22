#!/bin/zsh
# Builds "Johnny Studio.app" (own launcher + icon, pinnable to the Dock) and installs it to ~/Applications.
#   scripts/build_app.sh            # build + install to ~/Applications
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/scripts/app"
PYV=3.12
PYFW="/Library/Frameworks/Python.framework/Versions/$PYV"
BUILD="$(mktemp -d)"; APP="$BUILD/Johnny Studio.app"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

clang -O2 -arch arm64 -arch x86_64 -I"$PYFW/include/python$PYV" "$SRC/launcher.c" \
      -L"$PYFW/lib" -lpython$PYV -Wl,-rpath,"$PYFW/lib" -o "$APP/Contents/MacOS/johnny-studio"
cp "$SRC/boot.py" "$APP/Contents/Resources/boot.py"

"$ROOT/.venv/bin/python" "$SRC/make_icon.py" "$BUILD/icon.png"
ICONSET="$BUILD/AppIcon.iconset"; mkdir "$ICONSET"
for s in 16 32 128 256 512; do
  sips -z $s $s "$BUILD/icon.png" --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
  sips -z $((s*2)) $((s*2)) "$BUILD/icon.png" --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/AppIcon.icns"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
 <key>CFBundleName</key><string>Johnny Studio</string>
 <key>CFBundleDisplayName</key><string>Johnny Studio</string>
 <key>CFBundleIdentifier</key><string>local.johnny.studio</string>
 <key>CFBundleExecutable</key><string>johnny-studio</string>
 <key>CFBundleIconFile</key><string>AppIcon</string>
 <key>CFBundlePackageType</key><string>APPL</string>
 <key>CFBundleShortVersionString</key><string>0.2</string>
 <key>LSMinimumSystemVersion</key><string>11.0</string>
 <key>NSHighResolutionCapable</key><true/>
 <key>NSBluetoothAlwaysUsageDescription</key><string>Johnny Studio finds Johnny over Bluetooth to give it your Wi-Fi network.</string>
 <key>JohnnyStudioProject</key><string>$ROOT</string>
</dict></plist>
PLIST
codesign --force --deep -s - "$APP" >/dev/null 2>&1 || true

for DEST in "$ROOT" "$HOME/Applications"; do
  mkdir -p "$DEST"; rm -rf "$DEST/Johnny Studio.app"; cp -R "$APP" "$DEST/"
done
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$HOME/Applications/Johnny Studio.app" || true
rm -rf "$BUILD"
echo "Installed: $HOME/Applications/Johnny Studio.app (and a copy in $ROOT)"
