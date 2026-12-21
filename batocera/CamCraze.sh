#!/bin/bash
# CamCraze launcher for Batocera – install as /userdata/roms/ports/CamCraze.sh
# The bundle itself lives in /userdata/roms/ports/camcraze/ (see README.md).
#
# Environment overrides (optional):
#   CAMCRAZE_DIR     bundle directory           (default: next to this script, ./camcraze)
#   SDL_VIDEODRIVER    force kmsdrm / wayland / x11
#   CAMCRAZE_ARGS    extra arguments, e.g. "--debug" or "--software"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_DIR="${CAMCRAZE_DIR:-$SCRIPT_DIR/camcraze}"
LOG_DIR="/userdata/system/logs"
LOG="$LOG_DIR/camcraze.log"

mkdir -p "$LOG_DIR" 2>/dev/null || LOG="/tmp/camcraze.log"
# keep the log small: rotate once it exceeds 1 MB
if [ -f "$LOG" ] && [ "$(stat -c %s "$LOG" 2>/dev/null || echo 0)" -gt 1048576 ]; then
  mv -f "$LOG" "$LOG.1"
fi
exec >>"$LOG" 2>&1
echo "===== CamCraze start $(date '+%Y-%m-%d %H:%M:%S') ====="

if [ ! -x "$APP_DIR/camcraze" ]; then
  echo "ERROR: bundle not found at $APP_DIR/camcraze"
  exit 1
fi

export CAMCRAZE_HOME="$APP_DIR"   # config.json + highscores.json live here (writable /userdata)
export PYGAME_HIDE_SUPPORT_PROMPT=1

# --- display -----------------------------------------------------------------
# Batocera runs X11 on some boards, Wayland (labwc/sway) or plain KMS/DRM on others.
if [ -z "$DISPLAY" ] && [ -S /tmp/.X11-unix/X0 ]; then
  export DISPLAY=:0.0
fi
if [ -z "$SDL_VIDEODRIVER" ]; then
  if [ -n "$WAYLAND_DISPLAY" ]; then
    export SDL_VIDEODRIVER=wayland
  elif [ -n "$DISPLAY" ]; then
    export SDL_VIDEODRIVER=x11
  else
    export SDL_VIDEODRIVER=kmsdrm
  fi
fi
export SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS=0
export SDL_RENDER_VSYNC=1
echo "SDL_VIDEODRIVER=$SDL_VIDEODRIVER DISPLAY=${DISPLAY:-} WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-}"

# --- controllers ---------------------------------------------------------------
# Batocera's launcher usually exports SDL_GAMECONTROLLERCONFIG already (generated from
# EmulationStation's pad config). If not, use the first mapping database we can find.
if [ -z "$SDL_GAMECONTROLLERCONFIG" ]; then
  for db in "$APP_DIR/gamecontrollerdb.txt" \
            /userdata/system/configs/camcraze/gamecontrollerdb.txt \
            /usr/share/sdl2/gamecontrollerdb.txt \
            /usr/share/SDL2/gamecontrollerdb.txt; do
    if [ -f "$db" ]; then
      export SDL_GAMECONTROLLERCONFIG="$(grep -v '^#' "$db")"
      echo "Controller mappings: $db"
      break
    fi
  done
fi
export SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS=1

# --- run -------------------------------------------------------------------------
cd "$APP_DIR" || exit 1
start=$(date +%s)
# shellcheck disable=SC2086
"$APP_DIR/camcraze" $CAMCRAZE_ARGS "$@"
rc=$?
# Fast crash with the GPU renderer (unusual drivers)? Try once more with the software renderer.
if [ $rc -ne 0 ] && [ $(( $(date +%s) - start )) -lt 8 ]; then
  echo "Exit code $rc shortly after start – retrying with --software"
  # shellcheck disable=SC2086
  "$APP_DIR/camcraze" --software $CAMCRAZE_ARGS "$@"
  rc=$?
fi
echo "===== CamCraze exit $rc ====="
exit $rc
