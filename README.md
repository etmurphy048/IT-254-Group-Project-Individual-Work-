# AI Vision Pan Tracker
<img width="974" height="544" alt="image" src="https://github.com/user-attachments/assets/9d172aea-25a4-47dc-bc6f-3a2e26dec4dd" />

A person-following camera turret. A desktop/Raspberry Pi app runs YOLOv8-nano person
detection on a webcam feed, measures how far the target has drifted from the centre of
the frame, and streams correction commands over USB serial to an Arduino that drives a
pan servo. The servo keeps the person centred.

With several people in frame it locks onto the largest bounding box — the closest
person — and holds that lock rather than switching between them every frame.

Tracking is horizontal (pan) only — there is no tilt axis.

```
Webcam ──> Pi App.py ───── USB serial (115200) ─────> 254ProjectServo.ino ──> pan servo
           YOLOv8n ONNX      "<T:err_x,Kp,dz,step>"      smoothing + clamp       (D9)
           PyQt6 GUI
```

## Contents

| File | Role |
| --- | --- |
| `Pi App.py` | PyQt6 control app: camera capture, ONNX inference, live tuning sliders, manual jog, telemetry |
| `camera_sources.py` | Resolves webcam names and picks a capture backend, so the camera list reads "USB Video Device" rather than "Camera 1" |
| `254ProjectServo/254ProjectServo.ino` | Arduino firmware: parses serial commands, applies smoothing, moves the servo |

## Hardware

- Arduino (Uno/Nano or similar) on USB
- Hobby servo signal wire on **D9**, powered from its own 5–6 V supply with ground
  common to the Arduino — don't run a loaded servo off the Arduino's 5 V pin (can be run off the arduino, but may lead to stuttering/drops when using a Raspbery Pi)
- USB webcam (image of the one used in this project)
- <img width="450" height="450" alt="LOGQCMP_1" src="https://github.com/user-attachments/assets/d29b848e-fb96-413a-a1fa-55f7841421a9" />
- Host: Windows PC or Raspberry Pi 4/5

## [IT254 Project Documentation - Ethan Murphy.docx](https://github.com/user-attachments/files/35827358/IT254.Project.Documentation.-.Ethan.Murphy.docx)


## Setup

### 1. Firmware

Open `254ProjectServo/254ProjectServo.ino` in the Arduino IDE and upload it. The sketch
centers the servo at 1500 µs on boot.

The servo is attached as `panServo.attach(9, 500, 2500)` rather than plain
`attach(9)`. The Servo library's default pulse limits are 544–2400 µs, so without
the explicit range the 500 µs and 2500 µs ends of `PAN_MIN_US`/`PAN_MAX_US` would
be silently clamped by the library. The full 2000 µs span over 180° is also what
makes the jog command's 11.1 µs/degree conversion correct. If your servo cannot
take the full range, narrow both the constants and the `attach()` limits together.

### 2. Python environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / Raspberry Pi
source .venv/bin/activate
cd /home/username/Desktop/AI_Vision_Tracking

pip install -r requirements.txt
```

### 3. Get the model

`Pi App.py` loads `yolov8n.onnx` from the working directory. Model weights are not
committed — export one yourself:

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=onnx imgsz=320
```

`imgsz=320` matters: the app's `INPUT_SIZE` is 320×320 and letterboxes frames to match.
Put the resulting `yolov8n.onnx` next to `Pi App.py`.



### 4. Lego Model 
Check files for building instructions! It's Lego so there is no correct way to build and there may be multiple ways to do this part.  
<img width="447" height="447" alt="images" src="https://github.com/user-attachments/assets/5c8588a5-7e51-4c25-8957-79d06ec74e0d" />


### 5. Run

```bash

python3 "Pi App.py"
```

Then, in the window:

<img width="975" height="703" alt="image" src="https://github.com/user-attachments/assets/c90a6acf-9d80-43a1-ae33-14231984c217" />


1. **Scan** for cameras and pick one. Cameras are listed by device name.
2. **Refresh** serial ports, pick the Arduino's port, **Connect Serial**.
3. **Start Camera Feed** — detections appear with a centre reference line and the
   deadzone column drawn in. With more than one person in frame, the one being
   followed is outlined thickly and labelled `LOCK`; the rest are thin and grey.
4. **Enable Auto-Tracking** to start sending servo commands.

## Controls

| Control | Effect |
| --- | --- |
| ◀ / ▶ buttons, **Left** / **Right** arrow keys | Jog the servo by the step size |
| ● Center button, **Space** | Recentre to 90° (1500 µs) |
| Step Size | Degrees per jog (1–30) |
| Gain (Kp) | How hard the servo corrects per pixel of error (0.02–0.40) |
| Max Speed | Per-update movement cap in µs — lower is smoother, higher is snappier |
| Deadzone | Pixel error tolerated before the servo moves at all, which stops hunting |

Gain, speed and deadzone are live: they take effect mid-run without a restart, and are
sent with every tracking command rather than compiled into the firmware.

Telemetry shows the number of subjects detected, camera FPS, inference FPS, the
servo command rate, the reported servo position and the current pan error in pixels.

## Cameras

The dropdown lists cameras by the name the OS reports, because `cv2.VideoCapture`
takes only an index and that index is not stable — plug in or unplug a USB camera
and every index after it shifts, so "Camera 1" silently becomes a different device
between runs.

Names come from DirectShow on Windows (via the optional `pygrabber` package,
whose enumeration order matches OpenCV's indices) and from
`/sys/class/video4linux/video<N>/name` on Linux and the Raspberry Pi, which needs
nothing extra. Without `pygrabber` on Windows the app falls back to numbered
entries rather than guessing a name it cannot place.

Because the OS enumeration already *is* the camera list, Scan does not open each
index to test it. That keeps scanning near-instant and avoids repeatedly claiming
and releasing a camera, which can leave a flaky USB device slow to open.

### Frame rate and the capture backend

Some webcams advertise a frame-rate *range* rather than a fixed rate, and
OpenCV's DirectShow backend pins those to the slow end of it — `CAP_PROP_FPS`
will not move it. One USB webcam tested here runs at half the frame rate on
DirectShow that it does on Media Foundation. So on Windows the app streams
through Media Foundation, with DirectShow kept as a fallback.

Media Foundation used to be slow to open, which is why `camera_sources.py` sets
`OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0` at import time, before cv2 loads.
MSMF otherwise asks Media Foundation to negotiate a hardware transform chain
when opening a camera, and on some webcams that takes seconds and buys nothing:

| USB webcam, 640x480 | open time | frame rate |
| --- | --- | --- |
| MSMF, default | 4.15 — 9.52 s | 30 fps |
| MSMF, HW transforms off | **0.16 — 0.47 s** | 30 fps |
| DirectShow | 0.36 — 0.69 s | 15 fps |

With it off, MSMF opens faster than DirectShow *and* keeps double the frame
rate, so there is no longer a trade-off to configure. The variable is set with
`setdefault`, so exporting it yourself still wins.

Frames are **not** guaranteed to arrive at the requested 640x480. The app reads
each frame's real dimensions, centres the overlay on them, and scales the preview
to fit, so a camera that hands back 1280x720 still tracks correctly.

## Multiple subjects

The detector finds every person in frame. The turret follows the one with the
largest bounding box, since a bigger box means closer to the camera.

On the preview, the followed subject is drawn in a thick box labelled
`LOCK person 87%  (1 of 3)`, with a dot at its centre and a vertical tick down
to the frame edge showing what the servo is lining up on. It is green while
auto-tracking is driving the servo and amber while the lock is only being
previewed. Everyone else is a thin grey outline. The **Subjects** telemetry line
counts them.

### Why the lock is sticky

Picking the largest box every frame independently is not enough. Box area from
the detector jitters by a few percent frame to frame, so two people at a similar
distance overlap inside that noise and the winner alternates. Measured over 300
frames with two subjects 6% apart in size:

| Selection | Target switches | `err_x` swing |
| --- | --- | --- |
| Largest box, recomputed each frame | 36 | 295 px |
| Largest box with switch hysteresis | 0 | 6 px |

Each switch throws `err_x` across the frame and drags the servo with it, so the
turret oscillates between two people instead of following either. The subject
already locked therefore has to be beaten by `TARGET_SWITCH_MARGIN` (1.20, i.e.
20% bigger) before the lock moves. A rival 1.07x bigger does not take it; one
2.3x bigger takes it immediately.

The lock is matched between frames by centre position, within
`TARGET_MATCH_DISTANCE` (25% of frame width). If the locked subject leaves
frame, or moves further than that in one frame, the lock is dropped and the
largest remaining box is taken instead. Both constants are at the top of
`Pi App.py`.

Raise the margin to make the turret more stubborn about staying with one person;
lower it towards 1.0 to go back to plain per-frame largest-box behaviour.

## Why the turret pans slowly

Each tracking command moves the servo by `err_x * Kp`, clamped to `max_step`.
`err_x` is normalised to a 640-wide reference frame, so it never exceeds 320,
and the fastest possible movement per command is therefore `320 * Kp` — capped
again by **Max Speed**. Whichever is smaller is the real limit:

| Gain (Kp) | `320 * Kp` | Max Speed 16 | Max Speed 50 | Max Speed 120 |
| --- | --- | --- | --- | --- |
| 0.12 (default) | 38.4 µs | **16 µs** (Max Speed) | 38.4 µs (Gain) | 38.4 µs (Gain) |
| 0.20 | 64.0 µs | **16 µs** (Max Speed) | **50 µs** (Max Speed) | 64.0 µs (Gain) |
| 0.40 (max) | 128.0 µs | **16 µs** (Max Speed) | **50 µs** (Max Speed) | **120 µs** (Max Speed) |

At the defaults, Max Speed binds at 16 µs per command, so raising Gain alone
changes nothing. Raising Max Speed alone helps only up to 38.4 µs, where Gain
takes over. **To pan faster, raise both.**

Then multiply by the command rate, which inference limits (see **Servo Cmd/s**).
Full travel of 1000 µs, ignoring the deceleration as the subject centres:

| | 30 commands/s | 8 commands/s (Pi) |
| --- | --- | --- |
| Kp 0.12, Max Speed 16 | 2.1 s | 7.9 s |
| Kp 0.40, Max Speed 120 | 0.3 s | 1.0 s |

The servo also slows as the subject approaches the centre, because `err_x`
shrinks, and stops once inside the deadzone. That is deliberate — it is what
stops the turret hunting around the target.

### If the servo still will not reach the ends

Watch **Servo Pos** while jogging with the arrow keys:

- Readout stops at **2100 µs / 900 µs** — the board is running the old sketch,
  which clamped to that range. Re-upload.
- Readout reads `no reply (old sketch?)` — same conclusion, the firmware does
  not know `<PING>`.
- Readout reaches **2500 µs / 500 µs** and says **AT MAX / AT MIN**, but the horn
  does not move any further — the firmware is doing its job and the servo is at
  its own mechanical stop. Most hobby servos travel 120—180 degrees, not the full
  180 that a 500—2500 µs span implies. Narrow `PAN_MIN_US`/`PAN_MAX_US` and the
  `attach()` limits to match what yours can actually do, or it will buzz and
  stall against the stop.
- Readout climbs smoothly but slowly — that is the Gain/Max Speed limit above,
  not a range problem.

## Performance and the Raspberry Pi

Inference is about 95% of the per-frame cost. Measured on an 8-core x86 host at
`imgsz=320`: ONNX Runtime 12.1 ms (3 threads), letterbox 0.17 ms, preprocessing
1.04 ms, post-processing 0.003 ms. Micro-optimising the numpy around the model
is therefore pointless — `cv2.dnn.blobFromImage` was tried as a replacement for
the cvtColor/astype/transpose chain and measured *slower* (0.92x), so the
original code was kept.

What does matter:

**Capture runs in its own thread, keeping only the newest frame.** On a Pi,
inference is five to ten times slower than the camera, so frames queue up behind
it and get stale — acting on a frame from half a second ago aims the servo where
the subject used to be. A dedicated capture thread publishes only the most
recent frame and drops the rest. Simulating Pi-class inference (80 ms/frame)
against a 30 fps camera: the camera held 29.5 fps while detection ran at
10.5 fps, dropping 161 stale frames over nine seconds rather than queueing them.
Without this the camera is also throttled down to the inference rate.

**`CAP_PROP_BUFFERSIZE` is set to 1**, which asks the driver to queue as little
as possible. V4L2 on the Pi honours this; backends that do not simply ignore it.

**V4L2 captures are asked for MJPG.** USB webcams on Linux default to
uncompressed YUYV, which at 640x480 saturates USB bandwidth and holds the frame
rate down. MJPG shifts work onto the CPU but lets the camera run at its full
rate. It must be set before the frame size on V4L2, and cameras that cannot do
MJPG decline it harmlessly.

**Thread budget.** `INFERENCE_THREADS` leaves one core for capture and the GUI
(`cpu_count - 1`, capped at 4 — past that the gains are marginal, 12.1 ms at 3
threads versus 11.2 ms at 4). OpenCV's own pool is capped at 2 with
`cv2.setNumThreads(2)` so it does not fight ONNX Runtime for the same cores, and
the preview is scaled with a fast filter rather than a smooth one.

### Tuning the servo for a slower frame rate

The tracking command rate is limited by inference, not by the 50 Hz cap, so on a
Pi the firmware's error filter updates far more slowly than on a desktop. Since
the servo moves at most `max_step` per command, a drop from 30 to 8 commands a
second is a nearly fourfold reduction in how fast the turret can pan.

The **Servo Cmd/s** telemetry line shows the rate actually being achieved. If
the turret pans too slowly on the Pi, raise **Gain** or **Max Speed** rather
than assuming the desktop values carry over. **Camera FPS** and **Inference
FPS** are now separate readings: the first is what the camera delivers, the
second is how often the servo can be corrected.

> Tested on Windows only. The V4L2, MJPG and `BUFFERSIZE` paths are
> platform-guarded and could not be exercised on this machine — they follow
> standard practice for OpenCV on the Pi, but they are reasoned, not measured.

## Serial protocol

ASCII, newline-terminated, wrapped in angle brackets. Host to Arduino only.

| Command | Meaning |
| --- | --- |
| `<HOME>` | Centre the servo, reset the error filter |
| `<J:degrees>` | Manual jog, signed; converted at ~11.1 µs per degree (2000 µs / 180°) |
| `<T:err_x,Kp,deadzone,max_step>` | Tracking update, sent at 50 Hz while auto-tracking |
| `<PING>` | Ask for a position report |

The only reply the firmware ever sends is to `<PING>`:

| Reply | Meaning |
| --- | --- |
| `<P:micros,limit>` | Current pulse width, and whether it was clamped: `-1` at the minimum, `0` in range, `1` at the maximum |

Nothing is sent unsolicited. The 64-byte TX buffer blocks `Serial.write()` once
full, so a firmware that chattered on its own would stall its loop against a
host that was not reading. The app polls at 125 ms while the port is open and
shows the answer as **Servo Pos**. A sketch without the `<PING>` handler never
answers, so the readout showing `no reply (old sketch?)` means the board is
running older firmware than the editor.

`err_x` is the target's horizontal offset from frame centre, in the pixels of a
640-wide reference frame — negative means the person is left of centre. It is
scaled to that fixed reference (`REFERENCE_WIDTH` in `Pi App.py`) rather than sent
in raw frame pixels, so Gain and Deadzone mean the same thing whatever resolution
the camera actually delivers. Without it, a 1280-wide camera would report double
the error for the same physical offset, and so double the effective gain.

The sketch parses this stream one character at a time into a fixed buffer. It
does not use `String` or `readStringUntil()`: that call blocks for its 1000 ms
timeout when entered with only part of a command buffered, which at 50
commands/sec is long enough to overflow the 64-byte serial RX buffer and truncate
the commands queued behind it. A truncated command used to be glued onto the next
one and accepted, which could apply a deadzone of 0 and make the servo chase
every pixel of detection jitter. Framing on `<` and `>` instead discards the
fragment and resynchronises on the next command.

Firmware behaviour on a tracking update:

1. Low-pass filter the error (`SMOOTHING = 0.35`) to damp detection jitter.
2. Ignore it if the filtered error is inside the deadzone.
3. Otherwise step by `error × Kp`, clamped to `±max_step`.
4. Clamp absolute position to 500–2500 µs so the servo can't be driven into its stops.

## Implementation notes

- Inference runs in a `QThread`, so the GUI stays responsive; frames and stats reach the
  window through Qt signals.
- Serial writes are guarded by a `QMutex` — the tracking thread and the GUI's jog buttons
  share one connection.
- ONNX Runtime is pinned to the CPU provider with 3 intra-op threads, which leaves a core
  free for capture and UI on a 4-core Pi.
- Detections are filtered by confidence, reduced with OpenCV NMS, then mapped back through
  the letterbox transform to original frame coordinates. The largest-area box wins, which
  is a cheap proxy for "closest person", with hysteresis so the lock does not alternate
  between similarly sized subjects — see "Multiple subjects".
- If the servo chases away from the target instead of toward it, flip `panMicros -=` to
  `+=` in the sketch's tracking branch.

## Troubleshooting

| Symptom | Cause |
| --- | --- |
| `Model error: ...` on start | `yolov8n.onnx` missing from the working directory, or exported at the wrong `imgsz` |
| Servo oscillates around the target | Gain too high, or deadzone too small |
| Servo lags behind | Max Speed too low, or inference FPS too low for the motion |
| No serial ports listed | Arduino not connected, or missing USB driver (CH340 clones) |
| Camera opens but no detections | Scene lighting, or confidence threshold too strict for the distance |
| Turret jumps between two people | Raise `TARGET_SWITCH_MARGIN` in `Pi App.py` |
| Turret will not switch to someone closer | Lower `TARGET_SWITCH_MARGIN`; it needs them 20% bigger by default |
| Wrong person followed | It follows the largest box, so the closest; step the intended subject nearer the camera |
| Camera list shows "Camera 0" instead of names | `pygrabber` not installed (Windows only): `pip install pygrabber` |
| Feed takes several seconds to start | Media Foundation opening an older USB camera; see "Frame rate and the capture backend" |
| Camera FPS stuck around 5 | DirectShow pinned that camera to its slowest rate; needs the Media Foundation path |
| Inference FPS far below Camera FPS | Expected on a Pi; the servo is corrected at the Inference FPS rate, so tune Gain/Max Speed to it |
| Turret pans too slowly on the Pi | Low **Servo Cmd/s**; raise Gain **and** Max Speed together — see "Why the turret pans slowly" |
| Servo movement feels capped | Check **Servo Pos**; see "If the servo still will not reach the ends" |
| **Servo Pos** reads `no reply (old sketch?)` | The board is running firmware older than the editor; re-upload |

## Course

IT254 — Raspberry Pi and Arduino group project. This repository is my individual
contribution: the vision and control application, and the pan servo firmware.
