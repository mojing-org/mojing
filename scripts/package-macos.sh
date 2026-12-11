#!/usr/bin/env bash
# Package Mojing Studio as a native macOS `.app` bundle and compressed `.dmg` installer.
#
# Usage:
#   ./scripts/package-macos.sh
#   ./scripts/package-macos.sh --target aarch64-apple-darwin
#   ./scripts/package-macos.sh --sign "Developer ID Application: ..."
#   ./scripts/package-macos.sh --skip-build

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: package-macos.sh must be run on macOS (Darwin)." >&2
  exit 1
fi

APP_NAME="Mojing Studio"
BIN_NAME="mojing-studio"
BUNDLE_ID="org.mojing.studio"
ICON_SRC="$ROOT_DIR/docs/assets/icon-512.png"
DIST_DIR="$ROOT_DIR/dist"

SKIP_BUILD=false
TARGET_TRIPLE=""
SIGN_IDENTITY="-"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-build)
      SKIP_BUILD=true
      shift
      ;;
    --target)
      TARGET_TRIPLE="${2:-}"
      shift 2
      ;;
    --sign)
      SIGN_IDENTITY="${2:-}"
      shift 2
      ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

# Extract workspace version from Cargo.toml
VERSION="$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$ROOT_DIR/Cargo.toml" | head -n 1)"
if [[ -z "$VERSION" ]]; then
  VERSION="0.1.0"
fi

if [[ -n "$TARGET_TRIPLE" ]]; then
  ARCH_LABEL="${TARGET_TRIPLE%%-*}"
  BIN_PATH="$ROOT_DIR/target/$TARGET_TRIPLE/release/$BIN_NAME"
else
  ARCH_LABEL="$(uname -m)"
  BIN_PATH="$ROOT_DIR/target/release/$BIN_NAME"
fi

echo "==> Packaging $APP_NAME v$VERSION (macOS $ARCH_LABEL)"

# 1. Build release binary
if [[ "$SKIP_BUILD" == "false" ]]; then
  echo "==> Building release binary ($BIN_NAME)..."
  if [[ -n "$TARGET_TRIPLE" ]]; then
    cargo build --release -p "$BIN_NAME" --target "$TARGET_TRIPLE"
  else
    cargo build --release -p "$BIN_NAME"
  fi
fi

if [[ ! -f "$BIN_PATH" ]]; then
  echo "Error: Binary not found at $BIN_PATH" >&2
  exit 1
fi

# 2. Prepare dist directory and .app bundle skeleton
mkdir -p "$DIST_DIR"
APP_BUNDLE="$DIST_DIR/$APP_NAME.app"
CONTENTS_DIR="$APP_BUNDLE/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
RESOURCES_DIR="$CONTENTS_DIR/Resources"

rm -rf "$APP_BUNDLE"
mkdir -p "$MACOS_DIR" "$RESOURCES_DIR"

cp "$BIN_PATH" "$MACOS_DIR/$BIN_NAME"
chmod +x "$MACOS_DIR/$BIN_NAME"

# 3. Generate macOS .icns icon from docs/assets/icon-512.png
if [[ -f "$ICON_SRC" ]]; then
  echo "==> Generating AppIcon.icns from docs/assets/icon-512.png..."
  WORK_TMP="$(mktemp -d)"
  ICONSET_DIR="$WORK_TMP/AppIcon.iconset"
  mkdir -p "$ICONSET_DIR"

  sips -z 16 16     "$ICON_SRC" --out "$ICONSET_DIR/icon_16x16.png"      >/dev/null
  sips -z 32 32     "$ICON_SRC" --out "$ICONSET_DIR/icon_16x16@2x.png"   >/dev/null
  sips -z 32 32     "$ICON_SRC" --out "$ICONSET_DIR/icon_32x32.png"      >/dev/null
  sips -z 64 64     "$ICON_SRC" --out "$ICONSET_DIR/icon_32x32@2x.png"   >/dev/null
  sips -z 128 128   "$ICON_SRC" --out "$ICONSET_DIR/icon_128x128.png"    >/dev/null
  sips -z 256 256   "$ICON_SRC" --out "$ICONSET_DIR/icon_128x128@2x.png" >/dev/null
  sips -z 256 256   "$ICON_SRC" --out "$ICONSET_DIR/icon_256x256.png"    >/dev/null
  sips -z 512 512   "$ICON_SRC" --out "$ICONSET_DIR/icon_256x256@2x.png" >/dev/null
  cp "$ICON_SRC"                      "$ICONSET_DIR/icon_512x512.png"
  cp "$ICON_SRC"                      "$ICONSET_DIR/icon_512x512@2x.png"

  iconutil -c icns "$ICONSET_DIR" -o "$RESOURCES_DIR/AppIcon.icns"
  rm -rf "$WORK_TMP"
else
  echo "Warning: $ICON_SRC not found; packaging without AppIcon.icns" >&2
fi

# 4. Write Info.plist
cat > "$CONTENTS_DIR/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>$APP_NAME</string>
    <key>CFBundleExecutable</key>
    <string>$BIN_NAME</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>$BUNDLE_ID</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>$APP_NAME</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>$VERSION</string>
    <key>CFBundleVersion</key>
    <string>$VERSION</string>
    <key>LSMinimumSystemVersion</key>
    <string>12.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key>
    <true/>
    <key>NSHumanReadableCopyright</key>
    <string>Copyright © 2026 Leon Li · mojing-org</string>
</dict>
</plist>
EOF

# 5. Codesign .app (ad-hoc by default so Apple Silicon launches cleanly)
echo "==> Signing $APP_NAME.app (identity: $SIGN_IDENTITY)..."
codesign --force --deep --sign "$SIGN_IDENTITY" "$APP_BUNDLE"

# 6. Build compressed .dmg with /Applications drag-install symlink
DMG_NAME="Mojing-Studio-${VERSION}-macos-${ARCH_LABEL}.dmg"
DMG_PATH="$DIST_DIR/$DMG_NAME"
rm -f "$DMG_PATH"

DMG_STAGE="$(mktemp -d)"
cp -R "$APP_BUNDLE" "$DMG_STAGE/$APP_NAME.app"
ln -s /Applications "$DMG_STAGE/Applications"

echo "==> Creating DMG installer ($DMG_NAME)..."
hdiutil create \
  -volname "$APP_NAME $VERSION" \
  -srcfolder "$DMG_STAGE" \
  -ov \
  -format UDZO \
  "$DMG_PATH" >/dev/null

rm -rf "$DMG_STAGE"

APP_SIZE="$(du -sh "$APP_BUNDLE" | awk '{print $1}')"
DMG_SIZE="$(du -sh "$DMG_PATH" | awk '{print $1}')"

echo ""
echo "✅ macOS packaging complete!"
echo "   .app : $APP_BUNDLE ($APP_SIZE)"
echo "   .dmg : $DMG_PATH ($DMG_SIZE)"
