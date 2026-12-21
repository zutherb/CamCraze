# CamCraze

A local, motion-controlled game collection for the living room – inspired by camera
party games like the PlayStation EyeToy. You play with your whole body in front of a
USB webcam; the mirrored live image is the game background. Made for
**Batocera Linux on a PC (x86_64) or a Raspberry Pi 4 / Pi 5 (ARM64)**, installed as a
regular entry under *Ports*.

| Game | How to play |
| --- | --- |
| **Fruit Frenzy** | Fruit (watermelon, orange, apple, kiwi) flies up – swipe through it, build combos, avoid bombs. 60 s, 3 lives. |
| **Balloon Bounce** | Keep balloons in the air by bumping them. A 2nd and 3rd balloon join after 20 s / 45 s. |
| **Freeze Dance** | Dance on green, get ready on yellow, freeze on red – a wobble meter shows if you move. 3 lives, stricter every round. |
| **Super Keeper** | Balls fly out of the depth towards 8 target zones. Move inside the zone right before impact. Faster and faster, 3 lives. |
| **Fun Mirror** | Real-time distortion mirror: symmetry twin, bubble fisheye, ghost trail, neon comic, kaleidoscope, pop art. |
| **Punch Pads** | Pads pop up all over the screen – punch them before they vanish, gold pads score extra, spike mines cost a life. Combos, 60 s, 3 lives. |
| **Star Catcher** | Grab the falling stars before they hit the ground, stay away from the thunderclouds. Faster and faster, 3 lives. |
| **Turbo Runner** | Run on the spot – your motion is the runner's speed. Throw your arms up to jump the hurdles. How far in 60 s? |
| **Wall Rush** | A wall with a gap rushes towards you – **fit your body into the gap** before it arrives: step left or right, stand in the middle or duck. The yellow frame shows where the gap will be; your silhouette turns red where you would hit the wall. Needs body tracking (MediaPipe selfie segmentation); without it: wave inside the gap and keep the rest still. No camera: the mouse is your head. |
| **Block Storm** | Falling-block puzzle with the seven four-cell pieces. With hand tracking (MediaPipe): move your **open hand** and the piece follows left and right, moving it down drops the piece; **pinch** thumb and index finger with the other fingers open (OK sign) to turn it, once per pinch; **make a fist** to drop it all the way; pinch over HOLD to put it aside. `--debug` shows what the tracking sees (OPEN / GRAB). Without MediaPipe the piece is moved by waving (on it = turn, beside it = follow, below = drop). No camera: the mouse is the hand, left button pinches, right button makes a fist. Gamepad: D-pad, A = turn, up = hold. |

Everything is generated in code – graphics are vector drawings, sound effects and the
dance beat are synthesised with numpy. **No asset files are required.**

---

## Features

* **1920x1080 @ 60 FPS**, fullscreen. The camera is captured at 1280x720 MJPEG
  (detection works on scaled-down copies), uploaded as an SDL2 streaming texture and **scaled by the
  GPU**; game graphics are blended on top as a second texture
  (`camcraze/engine/display.py`). A software renderer is available as fallback.
* **Decoupled vision pipeline** (`engine/camera.py`, `engine/motion.py`): a background
  thread grabs from `/dev/video0` (V4L2, MJPEG), mirrors the image and runs frame
  differencing on a 320x180 grayscale frame (Gaussian blur → `absdiff` → threshold →
  dilate) plus a motion-history image for direction. The render loop never blocks.
  * `get_zone_motion(rect) -> float` – fraction of moving pixels in a hitbox (O(1) via integral images)
  * `get_motion_vector(rect) -> (dx, dy)` – rough direction of motion
  * `get_global_motion() -> float` – total motion in the image
  * All games only use the `TrackerBackend` interface (`engine/tracker.py`), so an
    ONNX/MoveNet pose backend can be added later without touching the games.
* **No camera? No problem:** CamCraze falls back to a simulated camera; the mouse
  pointer becomes a "hand" that the real motion detector sees (hold a mouse button for a
  bigger hand). If a webcam is plugged in later (Linux), it is picked up automatically.
* **Gamepad first:** SDL GameController API (uses `SDL_GAMECONTROLLERCONFIG`), with a
  raw-joystick fallback for unmapped pads; full keyboard fallback.
* **Fully hands-free:** wave over a game tile until its ring is full to start it; pause
  menu, game-over screen and quit dialog have motion buttons at the left/right screen
  edge; **wave both hands above your head** to go back (like Esc / B).
* Local **highscores** in `highscores.json`.
* Optional **robot mascot**: a robot next to the TV cheers on a new record and mourns a
  lost round (see below). Games only emit events (`engine/events.py`); integrations
  listen to them and are fully decoupled from the games.

### Controls

| Action | Gamepad | Keyboard |
| --- | --- | --- |
| Navigate | D-pad / left stick | Arrow keys |
| Confirm / play again | A | Enter / Space |
| Back / pause | B | Esc / Backspace |
| Pause | Start | P |
| Back to main menu (quit in the menu) | Start + Select, or Guide | M |
| Quit immediately | Hotkey + Start (Batocera) | Alt+F4 |
| Debug overlay (FPS, vision latency, motion mask, hitboxes) | – | D / F12 |

**Without a controller – with hand tracking (MediaPipe installed):** an *air click*
replaces all waving: hold your **open hand still** on a tile or button (the ring fills
halfway), then **pinch thumb and index finger** and hold briefly (the ring fills up).
Fists do not count, the raised hand is followed. **Back / Esc:** raise **both open
hands** into the upper half of the picture (wherever you stand) until the ring at the top is full.

**Without a controller – motion only (no hand tracking):**

| Action | Gesture |
| --- | --- |
| Start a game | Wave over its tile in the menu until the ring is full |
| Back / Esc | Wave **both hands above your head** (left and right of it) until the ring at the top is full – 1.2 s in menus, 2 s while playing (3 s in Freeze Dance) |
| … while playing | pauses the game |
| … while paused / on the game-over screen | back to the main menu |
| … in the main menu | opens the quit dialog |
| Resume / play again / menu / quit yes-no | Wave at the side buttons at chest height |

The back gesture needs *motion* in both upper zones at the same time. A held pose like
"hands on the head" is invisible to the frame-difference tracker, which only sees
motion; a pose backend behind `TrackerBackend` could add static poses later. After the
gesture fires, both hands have to calm down before it can fire again, so you cannot
accidentally go from "pause" straight to "quit".

---

## Project layout

How the game and its vision worker processes fit together, and why:
[docs/architecture.md](docs/architecture.md).

```
camcraze/
  app.py              main loop, scene switching, debug overlay, CLI
  menu.py             main menu
  scene.py            scene base class
  engine/
    vision.py         camera + tracking worker processes, game-side adapters
    shm.py, bus.py    shared-memory triple buffer, process bus
    camera.py         camera thread: USB webcam, Pi camera, dummy/mouse source
    motion.py         frame-difference MotionDetector (TrackerBackend)
    tracker.py        TrackerBackend interface
    display.py        GPU (SDL2 renderer) / software output
    sound.py          procedural sound synthesis, music player
    input.py          keyboard / gamepad → actions
    hands.py, body.py MediaPipe hand landmarks / body mask, mouse stand-ins
    pointer.py        air click (hold the open hand still, pinch)
    gestures.py       two-hand "back" gesture
    events.py         game events for integrations
    gfx.py, widgets.py  drawing helpers, motion buttons
    config.py, highscores.py
  integrations/
    robot.py          robot mascot via the robot's MCP server (stdlib only)
  games/
    base.py           BaseGame: intro, countdown, pause, HUD, game over, highscores
    physics.py        pure physics helpers
    fruit_slice.py  keepy_uppy.py  freeze_dance.py  goal_keeper.py  fun_mirror.py
tests/                pytest suite (runs without camera, display or audio device)
batocera/             build script, PyInstaller spec, launcher, gamelist entry
assets/music/         optional music for Freeze Dance
config.json
```

---

## Local development

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# optional: hand and body tracking (Block Storm, Wall Rush, pinch in the menu).
# --no-deps: mediapipe's extras would pull a second OpenCV and matplotlib
pip install --no-deps mediapipe==1.5.0 && pip install "absl-py~=2.3" "flatbuffers~=25.9" certifi

# with webcam, windowed, debug overlay on
python -m camcraze --windowed --debug

# macOS: allow camera access for your terminal app first
# (System Settings → Privacy & Security → Camera), otherwise the mouse mode starts

# without webcam: mouse simulation mode
python -m camcraze --windowed --dummy

# jump straight into a game
python -m camcraze --windowed --game freeze_dance
```

Other options: `--monitor N` (show on monitor N, 1 = primary; `--list-monitors`
lists them), `--software` (software renderer), `--config PATH`, `--frames N`
(quit after N frames), `--log-level DEBUG`. Run `python -m camcraze --help`.

### Tests

```bash
pytest
```

The suite feeds synthetic frames into the motion detector, checks the physics and
timing helpers, and plays every game for 90 simulated seconds with a fake tracker. It
uses SDL's dummy video/audio drivers, so it runs on CI and headless machines.

### Configuration (`config.json`)

| Key | Default | Meaning |
| --- | --- | --- |
| `camera.index` / `camera.device` | `0` / `/dev/video0` | Webcam (on Linux the device path wins if it exists) |
| `camera.width`, `height`, `fps`, `fourcc` | `1280`, `720`, `30`, `MJPG` | Capture format – the picture on screen; detection scales it down itself (640x360 saves CPU on slow machines) |
| `camera.mirror` | `true` | Mirror horizontally (natural "mirror" feeling) |
| `camera.fallback_to_dummy` | `true` | Use mouse simulation when no webcam is found |
| `motion.threshold` | `25` | Pixel difference (0–255) that counts as motion. Raise it for noisy cameras/dim rooms |
| `motion.sensitivity` | `1.0` | Multiplier for all motion values. Raise it if you are far from the camera |
| `motion.blur_kernel`, `dilate_iterations` | `5`, `2` | Noise suppression / blob growth |
| `motion.history_seconds` | `0.5` | How long motion is remembered for direction estimates |
| `display.width`, `height` | `1920`, `1080` | Logical resolution the games are laid out in (see below) |
| `display.renderer` | `gpu` | `gpu` or `software` |
| `display.fullscreen`, `fps`, `vsync` | `true`, `60`, `true` | |
| `display.monitor` | `1` | monitor for the game (1 = primary, 2 = second …); falls back to 1 if it is unplugged |
| `hands.enabled`, `model`, `max_hands` | `true`, `assets/models/hand_landmarker.task`, `2` | hand tracking for Block Storm; off automatically if mediapipe or the model is missing |
| `body.enabled`, `model` | `true`, `assets/models/selfie_segmenter.tflite` | body tracking for Wall Rush; off automatically if mediapipe or the model is missing |
| `audio.enabled`, `volume`, `music_dir` | `true`, `0.8`, `assets/music` | |
| `gestures.back_enabled` | `true` | Two-hand wave above the head = back |
| `gestures.dwell`, `dwell_in_game` | `1.2`, `2.0` | Hold time in menus / while playing (seconds) |
| `gestures.threshold` | `0.10` | Motion needed in each of the two zones |
| `menu_motion_select` | `true` | Start games by waving at menu tiles |
| `debug` | `false` | Show the debug overlay at start |
| `highscores_file` | `highscores.json` | Relative to the app directory |

**Screen resolution is adapted automatically.** The games always work in the logical
1920x1080 space; the output is scaled to whatever the screen provides – 720p, 1080p,
16:10 monitors (with black bars) or 4K. Fullscreen uses the native desktop resolution,
`--windowed` opens a window that fits the desktop (max. 85 %) and can be resized.

Relative paths are resolved against `$CAMCRAZE_HOME` if set, otherwise the bundle
directory (frozen build) or the project root.

### Music for Freeze Dance

Drop `.ogg`, `.mp3`, `.wav` or `.flac` files into `assets/music/` (in the bundle:
`/userdata/roms/ports/camcraze/assets/music/`). A random track is picked per round.
Without files, a procedurally generated beat is used.

---

## Robot mascot (optional)

A robot with an MCP server – developed for the
[PiCrawler](https://github.com/zutherb/picrawler) – can react to the games. CamCraze
is just another MCP client of the robot (like Claude Code): it uses only the robot's
public tools `do_action` and `say`. **No robot code is changed or imported**; all
safety stays on the robot (one movement at a time, battery and obstacle locks, its
arbiter). An unreachable robot never slows the game down; it is retried every 15 s.

| Game event | Robot |
| --- | --- |
| CamCraze starts | stands up, nods, "I am your game console now!" |
| Game starts | stands up (after sitting down sadly) |
| New highscore | looks up and bounces (`sit` / `stand` twice), nods, cheers |
| Top-5 result | `nod`, `sit`, `stand`, "Well done!" |
| Lost (no leaderboard entry) | `look down` → `shake head` → `sit`, "Oh no …" |
| Life lost | short `shake head` (at most every 6 s, only while idle) |
| CamCraze quits | nods, says goodbye, sits down |

All reactions keep the robot's feet in place, so it can stand on a shelf or cabinet:
only `stand`, `sit`, `nod`, `shake head` and `look …` are sent; `walk`/`turn` are never
used. `robot.actions` is the allow-list – shorten it to restrict the robot further.
`dance`, `excited` and `push up` shift the body and are not used by any reaction.

Speech is German by default (`robot.language`: `de` / `en`) and limited to one
sentence every 10 s.

**Setup on the robot (configuration only):** enable its MCP server and add a client
for CamCraze with scope `move` (and `say: true` for speech), e.g. in the PiCrawler's
Ansible `group_vars`:

```yaml
picrawler_mcp_enabled: true
picrawler_mcp_clients:
  - name: camcraze
    scope: move
    say: true
    token_sha256: "{{ vault_mcp_token_sha256_camcraze }}"
```

Create the token with `python3 -m services.mcp.token camcraze` in the PiCrawler
repo; the robot keeps only its hash.

**Setup in CamCraze:** put the token and the robot's CA certificate (`ca.crt`, also
served at `https://<robot>/ca.crt`) on the console and switch it on in `config.json`:

```json
"robot": {
  "enabled": true,
  "url": "https://picrawler.local:8090/mcp",
  "token_file": "~/.config/camcraze/robot.token",
  "ca_file": "~/.config/camcraze/robot-ca.crt",
  "language": "de",
  "speak": true,
  "react_to_lives": true,
  "actions": ["stand", "sit", "nod", "shake head", "look up", "look down", "look left", "look right"]
}
```

The token can also come from `$CAMCRAZE_ROBOT_TOKEN`. On Batocera use paths under
`/userdata` (e.g. `/userdata/roms/ports/camcraze/robot.token`). Status and refusals
are in the log (`Robot connected`, `Robot refused …`).

Limits of this decoupled approach: the robot cannot start CamCraze by voice (its
agent does not know that command, and its MCP server offers no speech input), and only
the robot's existing actions are used – the "sad" reaction is composed of
`look down`, `shake head` and `sit`. If the robot's own arm gestures (right arm up =
stand, left arm up = sit) react to the players, switch them off in the robot's
configuration.

## Raspberry Pi with a monitor (Ansible)

CamCraze also runs on a Raspberry Pi 5 (Raspberry Pi OS / Debian 13, 64-bit) with a
monitor – no desktop needed, it draws straight to the screen (KMS/DRM). The camera
source `auto` takes a plugged-in USB webcam first and the Pi camera module
(picamera2) otherwise (`camera.source`: `auto`, `uvc`, `picamera2`).

The playbook in `deploy/ansible/` installs it next to whatever else runs on the Pi:

* system user `camcraze` (groups video, render, input, audio; no login)
* program and Python environment in `/opt/camcraze` (root-owned)
* `config.json`, highscores and log in `/var/lib/camcraze` (config kept on updates)
* `camcraze.service` – not started at boot by default; the services in
  `camcraze_pause_services` (e.g. the robot's camera/vision service) are stopped
  while it runs and started again when it ends
* `camcraze_config` sets single values in the Pi's `config.json` (the rest is kept)

```bash
cd deploy/ansible
cp inventory/hosts.example.yml inventory/hosts.yml   # host, admin user, services to pause
ansible-playbook site.yml --check --diff              # dry run
ansible-playbook site.yml

# on the Pi (or via ssh): play, then quit from the menu
sudo systemctl start camcraze
journalctl -u camcraze -f        # or /var/lib/camcraze/camcraze.log
```

## Building the bundle for Batocera

Batocera's root filesystem is read-only and has no `pip`/`apt`, so CamCraze ships as
a self-contained PyInstaller `--onedir` bundle (Python, pygame-ce with SDL2,
opencv-python-headless and numpy included). PyInstaller cannot cross-compile: build
on Linux with the same CPU type as the Batocera machine – `x86_64` for a PC, `arm64`
for a Raspberry Pi 4/5.

**Option A – natively on Linux** (any x86_64 Debian/Ubuntu PC, a live USB stick or WSL2
for a PC bundle; Raspberry Pi OS 64-bit for a Pi bundle):

```bash
sudo apt install -y python3-venv binutils     # Python 3.11+
batocera/build_bundle.sh                      # builds for this machine's CPU
```

**Option B – with Docker on any machine** (e.g. Docker Desktop on a Mac):

```bash
batocera/build_bundle.sh --docker --arch x86_64   # Batocera PC
batocera/build_bundle.sh --docker --arch arm64    # Batocera Raspberry Pi 4/5
```

Building for the other CPU type runs under emulation and is slower; on Linux hosts
register QEMU first (`docker run --privileged --rm tonistiigi/binfmt --install all`),
Docker Desktop has it built in.

Both build inside Debian Bookworm (glibc 2.36), which runs on current Batocera
releases. The script runs the test suite, builds the bundle, smoke-tests the frozen
binary headlessly and writes:

```
dist/camcraze-batocera-x86_64.tar.gz   (or …-arm64.tar.gz)
  camcraze/            the bundle (executable "camcraze", config.json, assets/)
  CamCraze.sh          launcher for the Ports menu
  CamCraze.sh.keys     Hotkey+Start → quit (evmapy)
  gamelist_snippet.xml   EmulationStation entry
```

## Installing on Batocera

Batocera's default SSH login is `root` / `linux` (change it in the Batocera menu).
Replace `batocera.local` with the IP of your Batocera machine if needed, and `x86_64`
with `arm64` for a Raspberry Pi.

```bash
# 1. copy the archive
scp dist/camcraze-batocera-x86_64.tar.gz root@batocera.local:/userdata/

# 2. unpack into the ports folder
ssh root@batocera.local '
  mkdir -p /userdata/roms/ports &&
  tar -xzf /userdata/camcraze-batocera-x86_64.tar.gz -C /userdata/roms/ports &&
  chmod +x /userdata/roms/ports/CamCraze.sh /userdata/roms/ports/camcraze/camcraze &&
  rm /userdata/camcraze-batocera-x86_64.tar.gz'
```

3. Add the entry from `gamelist_snippet.xml` to `/userdata/roms/ports/gamelist.xml`
   (inside `<gameList>`; create the file with the snippet's content if it does not
   exist). The `<folder … hidden>` entry hides the bundle directory from the list.
4. In EmulationStation: *Main menu → Game settings → Update gamelists*. CamCraze now
   appears under **Ports**.

Updating later: repeat steps 1–2. `config.json` is overwritten by the archive – back
it up first if you changed it; `highscores.json` is kept.

### Troubleshooting on the TV

* **Log:** `/userdata/system/logs/camcraze.log` (camera, renderer, controllers, errors).
* **Black screen / crash at start:** the launcher automatically retries with
  `--software`. You can force a driver:
  `SDL_VIDEODRIVER=kmsdrm` (or `wayland` / `x11`) in front of the command, or
  `CAMCRAZE_ARGS="--software"`.
* **Webcam:** must be a UVC (USB) camera. Check it is visible with
  `ls /dev/video*`; set `camera.device` in `config.json` if it is not `/dev/video0`.
  The Raspberry Pi camera module (libcamera) is not a UVC device.
* **Motion too sensitive / not sensitive enough:** press `D` with a keyboard (or start
  with `CAMCRAZE_ARGS="--debug"`) to see the motion mask and hitbox values, then tune
  `motion.threshold` and `motion.sensitivity`. Good lighting and 2–3 m distance help.
* **Hands imprecise or laggy:** look at the `perf:` lines in the log. If `camera`
  shows clearly less than 30 fps (e.g. 12.5), the room is too dark: most webcams
  lengthen the exposure in dim light and drop their frame rate, and the long
  exposure also blurs moving hands. More light in front of you fixes both.
* **Gamepad not reacting:** CamCraze uses Batocera's `SDL_GAMECONTROLLERCONFIG` if set;
  otherwise you can place a `gamecontrollerdb.txt` next to the executable. Unmapped pads
  still work through the raw joystick fallback (button 0 = confirm, 1 = back).

## License

Copyright 2026 Bernd Zuther

Licensed under the [Apache License, Version 2.0](LICENSE).
