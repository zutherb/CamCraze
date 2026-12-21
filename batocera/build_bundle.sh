#!/usr/bin/env bash
# Builds a self-contained bundle of CamCraze (Python + pygame-ce + OpenCV + numpy)
# with PyInstaller --onedir, ready to copy onto Batocera's read-only system.
# PyInstaller cannot cross-compile: the bundle is built for the CPU it is built on.
#
# Usage:
#   batocera/build_bundle.sh                         # natively on Linux: x86_64 PC or ARM64 Pi
#   batocera/build_bundle.sh --docker                # Docker or Podman, for this machine's CPU
#   batocera/build_bundle.sh --docker --arch x86_64  # Docker, Batocera PC bundle (QEMU on ARM hosts)
#   batocera/build_bundle.sh --docker --arch arm64   # Docker, Batocera Pi 4/5 bundle (QEMU on x86 hosts)
#
# Result: dist/camcraze-batocera-<x86_64|arm64>.tar.gz containing
#   camcraze/            → copy to /userdata/roms/ports/camcraze/
#   CamCraze.sh          → copy to /userdata/roms/ports/CamCraze.sh
#   CamCraze.sh.keys     → copy to /userdata/roms/ports/CamCraze.sh.keys
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_IMAGE="${PYTHON_IMAGE:-python:3.11-slim-bookworm}"   # glibc 2.36 → runs on newer Batocera glibc
PYTHON="${PYTHON:-python3}"
BUILD_DIR="$ROOT/build"
DIST_DIR="$ROOT/dist"

log() { printf '\033[1;36m==> %s\033[0m\n' "$*"; }
die() { printf '\033[1;31mError: %s\033[0m\n' "$*" >&2; exit 1; }

norm_arch() {
  case "$1" in
    x86_64|amd64|x64|pc) echo x86_64 ;;
    aarch64|arm64|pi) echo arm64 ;;
    *) die "unsupported architecture: $1 (x86_64 or arm64)" ;;
  esac
}

mode="native"
host_arch="$(norm_arch "$(uname -m)")"
arch=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --docker) mode="docker" ;;
    --in-container) mode="container" ;;
    --force-native) mode="force" ;;
    --arch) shift; arch="$(norm_arch "${1:-}")" ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) die "unknown option: $1 (use --docker, --arch or --help)" ;;
  esac
  shift
done
arch="${arch:-$host_arch}"
ARCHIVE="$DIST_DIR/camcraze-batocera-$arch.tar.gz"

if [[ "$mode" == "docker" ]]; then
  ENGINE="${CONTAINER_ENGINE:-$(command -v docker || command -v podman || true)}"
  [[ -n "$ENGINE" ]] || die "neither docker nor podman found"
  platform="linux/$([[ "$arch" == x86_64 ]] && echo amd64 || echo arm64)"
  if [[ "$arch" != "$host_arch" ]]; then
    log "Cross-building on $host_arch: make sure QEMU binfmt is registered, e.g."
    log "  docker run --privileged --rm tonistiigi/binfmt --install ${platform#linux/}"
  fi
  log "Building inside $PYTHON_IMAGE ($platform)"
  "$ENGINE" run --rm --platform "$platform" \
    -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
    -v "$ROOT":/src -w /src "$PYTHON_IMAGE" \
    bash batocera/build_bundle.sh --in-container
  log "Done: $ARCHIVE"
  exit 0
fi

if [[ "$arch" != "$host_arch" ]]; then
  die "this machine is $host_arch, PyInstaller cannot build for $arch here – use --docker --arch $arch"
fi
if [[ "$mode" == "native" && "$(uname -s)" != "Linux" ]]; then
  die "Batocera bundles must be built on Linux – use --docker (or --force-native for a local test build)"
fi

if [[ "$mode" == "container" ]]; then
  log "Installing build tools in container"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  # binutils: PyInstaller needs objdump/strip; libgl/glib are not needed for opencv-*-headless
  apt-get install -y -qq --no-install-recommends binutils >/dev/null
  PYTHON=python3
fi

"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 11), sys.version' \
  || die "Python 3.11+ required (found $("$PYTHON" --version 2>&1))"

log "Creating build venv"
rm -rf "$BUILD_DIR/venv" "$BUILD_DIR/pyinstaller" "$DIST_DIR/camcraze" "$DIST_DIR/bundle"
mkdir -p "$BUILD_DIR" "$DIST_DIR"
"$PYTHON" -m venv "$BUILD_DIR/venv"
VPY="$BUILD_DIR/venv/bin/python"
"$VPY" -m pip install --quiet --upgrade pip wheel
"$VPY" -m pip install --quiet "$ROOT[build,dev]"
# hand tracking: mediapipe without its extras (they would pull a second OpenCV and matplotlib)
"$VPY" -m pip install --quiet --no-deps "mediapipe==1.5.0" && \
  "$VPY" -m pip install --quiet "absl-py~=2.3" "flatbuffers~=25.9" certifi || \
  log "mediapipe not available for this platform – Block Storm uses motion control"

log "Running tests"
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy "$VPY" -m pytest -q -p no:cacheprovider "$ROOT/tests"

log "Running PyInstaller"
"$VPY" -m PyInstaller "$ROOT/batocera/camcraze.spec" --noconfirm --clean \
  --distpath "$DIST_DIR/bundle" --workpath "$BUILD_DIR/pyinstaller"

APP="$DIST_DIR/bundle/camcraze"
log "Adding config, assets and launcher"
cp "$ROOT/config.json" "$APP/config.json"
mkdir -p "$APP/assets/music"
cp -R "$ROOT/assets/." "$APP/assets/" 2>/dev/null || true
cp "$ROOT/README.md" "$APP/README.md"
cp "$ROOT/LICENSE" "$APP/LICENSE"
cp "$ROOT/batocera/CamCraze.sh" "$DIST_DIR/bundle/CamCraze.sh"
cp "$ROOT/batocera/CamCraze.sh.keys" "$DIST_DIR/bundle/CamCraze.sh.keys"
cp "$ROOT/batocera/gamelist_snippet.xml" "$DIST_DIR/bundle/gamelist_snippet.xml"
chmod +x "$DIST_DIR/bundle/CamCraze.sh" "$APP/camcraze"

log "Smoke test of the frozen bundle (headless, 120 frames)"
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy CAMCRAZE_HOME="$(mktemp -d)" \
  "$APP/camcraze" --dummy --windowed --software --frames 120 --log-level WARNING

log "Packing $ARCHIVE"
tar -C "$DIST_DIR/bundle" -czf "$ARCHIVE" camcraze CamCraze.sh CamCraze.sh.keys gamelist_snippet.xml

if [[ "$mode" == "container" && -n "${HOST_UID:-}" ]]; then
  chown -R "$HOST_UID:${HOST_GID:-$HOST_UID}" "$BUILD_DIR" "$DIST_DIR"
fi
du -sh "$APP" "$ARCHIVE"
log "Done: $ARCHIVE"
