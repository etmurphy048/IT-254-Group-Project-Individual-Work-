# AI Vision Pan Tracker

A person-following camera turret. A desktop/Raspberry Pi app runs YOLOv8-nano person
detection on a webcam feed, measures how far the target has drifted from the center of
the frame, and streams correction commands over USB serial to an Arduino that drives a
pan servo. The servo keeps the person centred.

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
| `254ProjectServo/254ProjectServo.ino` | Arduino firmware: parses serial commands, applies smoothing, moves the servo |

## Hardware

- Arduino MEGA2560 on USB
- Hobby servo signal wire on **D9**, powered from its own 5–6 V supply with ground
  common to the Arduino — don't run a loaded servo off the Arduino's 5 V pin
- USB webcam
- Host: Windows PC or Raspberry Pi 4/5
- A few Lego Parts to make a basw to hold the servo and webcam

## Setup

### 1. Firmware

Open `254ProjectServo/254ProjectServo.ino` in the Arduino IDE and upload it. The sketch
centres the servo at 1500 µs on boot.

### 2. Python environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / Raspberry Pi
source .venv/bin/activate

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

### 4. Run

```bash
python "Pi App.py"
```

Then, in the window:

1. **Scan** for cameras and pick one.
2. **Refresh** serial ports, pick the Arduino's port, **Connect Serial**.
3. **Start Camera Feed** — detections appear with a centre reference line and the
   deadzone column drawn in.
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

Telemetry shows camera FPS, inference FPS and the current pan error in pixels.

## Serial protocol

ASCII, newline-terminated, wrapped in angle brackets. Host to Arduino only.

| Command | Meaning |
| --- | --- |
| `<HOME>` | Centre the servo, reset the error filter |
| `<J:degrees>` | Manual jog, signed; converted at ~11.1 µs per degree |
| `<T:err_x,Kp,deadzone,max_step>` | Tracking update, sent at 50 Hz while auto-tracking |

`err_x` is the target's horizontal offset from frame centre in pixels — negative means
the person is left of centre.

Firmware behaviour on a tracking update:

1. Low-pass filter the error (`SMOOTHING = 0.35`) to damp detection jitter.
2. Ignore it if the filtered error is inside the deadzone.
3. Otherwise step by `error × Kp`, clamped to `±max_step`.
4. Clamp absolute position to 900–2100 µs so the servo can't be driven into its stops.

## Implementation notes

- Inference runs in a `QThread`, so the GUI stays responsive; frames and stats reach the
  window through Qt signals.
- Serial writes are guarded by a `QMutex` — the tracking thread and the GUI's jog buttons
  share one connection.
- ONNX Runtime is pinned to the CPU provider with 3 intra-op threads, which leaves a core
  free for capture and UI on a 4-core Pi.
- Detections are filtered by confidence, reduced with OpenCV NMS, then mapped back through
  the letterbox transform to original frame coordinates. The largest-area box wins, which
  is a cheap proxy for "closest person".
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

## Course

IT254 — Raspberry Pi and Arduino group project. This repository is my individual
contribution: the vision and control application, and the pan servo firmware.
