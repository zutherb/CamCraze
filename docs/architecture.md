# CamCraze architecture

CamCraze is one application made of **three processes**: the game itself and two
vision workers. They share data through shared memory and talk over a small
process bus. This page explains the parts, how data flows, and why it is built
this way.

## Why processes

Python threads share one interpreter lock (the GIL): only one thread runs Python
code at a time. On a Raspberry Pi 5 the game loop holds the lock most of the
time; measured on the Pi, the camera thread then dropped from 30 to about
**4 frames per second**, so hands jumped between frames and the air click never
settled. A worker *process* has its own interpreter and its own lock, so camera,
motion detection and MediaPipe run truly in parallel on the other CPU cores.

## Overview

```mermaid
flowchart LR
    subgraph game["Game process"]
        loop["Game loop<br/>scenes, games, drawing"]
        rc["RemoteCamera"]
        sm["SharedMotion<br/>(TrackerBackend)"]
        rh["RemoteHands"]
        rb["RemoteBody"]
        pb["ProcessBus"]
        eb["EventBus<br/>(game events)"]
        robot["Integrations<br/>e.g. robot mascot"]
    end
    subgraph cam["Camera process"]
        src["Camera thread<br/>USB webcam / Pi camera / dummy"]
        md["MotionDetector"]
    end
    subgraph trk["Tracking process"]
        mph["MediaPipe hands"]
        mpb["MediaPipe body"]
    end

    src --> md
    src -- "frames (full size)" --> rc
    md -- "motion data" --> sm
    src -- "frames (640 px)" --> mph
    src -- "frames (640 px)" --> mpb
    mph -- "hands" --> rh
    mpb -- "body mask" --> rb
    pb <-. "events / commands" .-> cam
    pb <-. "events / commands" .-> trk
    loop --> eb --> robot
```

Solid arrows are **data streams** in shared memory, dotted arrows are **messages**
on the process bus.

| Process | Runs | Code |
| --- | --- | --- |
| Game | pygame window, scenes and games, input, sound, highscores, integrations | `camcraze/app.py`, `menu.py`, `games/` |
| Camera | opens the camera (USB webcam first, then Pi camera, else mouse dummy), mirrors and crops the picture, frame-difference motion detection | `engine/vision.py` → `camera_worker`, `engine/camera.py`, `engine/motion.py` |
| Tracking | MediaPipe hand landmarks (pinch, fist, pointing) and selfie segmentation (body mask); started on first use | `engine/vision.py` → `tracking_worker`, `engine/hands.py`, `engine/body.py` |

## Two kinds of communication

| | Data streams | Messages |
| --- | --- | --- |
| What | camera frames, motion data, hands, body mask | camera status, statistics, log records, commands |
| How often | 10–30 times a second, up to 2.7 MB each | rare (≈ once a second, or on change) |
| What matters | only the **newest** state | **every** message, in order |
| Transport | shared-memory triple buffer (`engine/shm.py`) | process bus over pipes (`engine/bus.py`) |

### Shared-memory triple buffer

One writer, one reader, three slots: the writer fills its *back* slot and
publishes it; the reader swaps in the newest published slot as its *front* slot
and reads it without copying, undisturbed, until it asks for a newer one. Only
the swap of the three slot indices is guarded by a lock (microseconds), so
neither side waits for the other's work, and old data is simply overwritten –
nothing queues up when one side is slower.

| Buffer | Writer → reader | Content |
| --- | --- | --- |
| `frames` | camera → game | RGB picture for the screen (up to the configured camera size) |
| `small` | camera → tracking | the same picture at 640 px width for MediaPipe |
| `motion` | camera → game | motion mask and its integral images (320x180) |
| `hands` | tracking → game | up to 4 hands: position, pinch/fist/pointing, fingertip |
| `body` | tracking → game | person mask 96x54 |

The game process creates all buffers and removes them at shutdown.

### Process bus

Each worker has one duplex pipe to the game process. `ProcessBus` polls all of
them once per frame, never blocking, and calls the handlers subscribed to a
topic. Messages are `(topic, data)` with a small dict.

| Topic | Direction | Data |
| --- | --- | --- |
| `camera` | camera → game | status, source, dummy?, fps (on start and every second) |
| `tracking` | tracking → game | ms per hand / body detection (every second) |
| `tracking_error` | tracking → game | which model could not be loaded, why |
| `log` | worker → game | level, logger name, message – the game writes the log file |
| `pointer` | game → camera | mouse position for the dummy camera |
| `hands`, `body` | game → tracking | switch hand / body tracking on or off |
| `hands_interval` | game → tracking | seconds between hand detections (scenes ask for less while playing) |
| `stop` | game → worker | shut down |

The **EventBus** (`engine/events.py`) is a separate, in-process bus for *game*
events (`game_start`, `game_over`, …) that integrations like the robot mascot
listen to. The two buses have different jobs: one connects processes, the
other decouples the games from whoever listens to them.

#### Why not MQTT, ZeroMQ or Redis

All three processes belong to one application on one machine. A broker (MQTT,
Redis) would be an extra service to install and run on Batocera and macOS;
ZeroMQ would add a native dependency to the bundle. Pipes and shared memory are
in Python's standard library and run everywhere. Because the transport sits
behind `ProcessBus`, it can be swapped later – for example for MQTT if the robot
should listen to game events directly.

## Same interfaces in both modes

The game side offers the same interfaces as the in-process classes, so games
never know where vision runs:

| Interface | In the game process (threads) | With worker processes |
| --- | --- | --- |
| camera | `Camera` | `RemoteCamera` |
| `TrackerBackend` (motion queries) | `MotionDetector` | `SharedMotion` (same queries, data from the camera process; refreshed once per frame so all queries of a frame agree) |
| `HandSource` | `MediaPipeHands` | `RemoteHands` |
| `BodySource` | `MediaPipeBody` | `RemoteBody` |

Threads are used when `multiprocess` is `false` in `config.json`, when a test
injects its own tracker, or when the worker processes cannot be started (the
game logs a warning and goes on). Without a camera, the mouse plays the hand
(`MouseHands`, `MouseBody`) in the game process.

## Lifecycle

* **Start:** the game creates the buffers, spawns the camera process (`spawn`,
  never `fork` – the game process holds SDL/GPU state) and waits until it
  reports its camera status (opening a webcam can take a few seconds).
* **Tracking** starts on first use: the menu's air click or a game asking for
  hands or the body mask.
* **Every frame** the game polls the bus and refreshes the motion data.
* **Every second** it checks the workers; a worker that died is restarted (up
  to three times) and logged.
* **Shutdown:** `stop` to every worker, join (terminate after 3 s), shared
  memory unlinked.

## Inside the game process

The game loop (`App.step`) runs at the display's frame rate: input → hand
pointer → scene update → camera picture → drawing → present. Every 10 seconds
it logs a `perf:` line (frame rate, milliseconds per section, camera fps, hand
detection time), which is how the Pi's camera starvation was found.

Hand input is shared by all scenes through the **air click** (`engine/pointer.py`):
hold the open hand still over a button, then pinch. Every hand is tracked on its
own, so two hands never block each other. Scenes say how many hand detections
per second they need (`Scene.hand_rate`): menus and Block Storm as many as
possible, other games five per second for the "both hands up" pause gesture.
