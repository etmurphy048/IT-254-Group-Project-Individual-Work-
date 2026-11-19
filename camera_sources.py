"""Enumerate webcams with human-readable names, index-aligned with OpenCV.

`cv2.VideoCapture(index)` only takes a number, and that number is not stable:
plug in or unplug a USB camera and every index after it shifts. This module maps
those indices back to the device names the OS reports, so the UI can show
"USB Video Device" instead of "Camera 1".

Platform support:
  Windows  - DirectShow enumeration via the optional `pygrabber` package. Its
             ordering is the same ordering OpenCV's CAP_DSHOW/CAP_MSMF backends
             use, so names line up with indices. Falls back to a PowerShell
             PnP query, and then to no names at all.
  Linux/Pi - /sys/class/video4linux/video<N>/name, which is index-aligned by
             definition.
  macOS    - not supported; callers fall back to "Camera <N>".
"""

import glob
import os
import re
import subprocess
import sys

# Set before OpenCV's Media Foundation backend initialises, which is why this
# module is imported ahead of cv2.
#
# MSMF asks Media Foundation to build a hardware transform chain when it opens
# a camera. On some webcams that negotiation takes seconds while achieving
# nothing: measured on one USB webcam here, opening dropped from 4.2-9.5s to
# 0.2-0.5s with it off, at an identical 30 fps. setdefault so an explicit
# environment setting still wins.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

__all__ = [
    "enumerate_cameras",
    "list_camera_names",
    "describe_camera",
    "open_capture",
    "preferred_backends",
]


def _names_windows_pygrabber():
    """DirectShow device names in index order, or None if pygrabber is absent."""
    try:
        from pygrabber.dshow_graph import FilterGraph
    except Exception:
        return None
    try:
        return list(FilterGraph().get_input_devices())
    except Exception:
        return None


def _names_windows_powershell():
    """Camera-class PnP friendly names. Ordering is best-effort, not guaranteed."""
    script = (
        "Get-CimInstance Win32_PnPEntity | "
        "Where-Object { $_.PNPClass -eq 'Camera' -and $_.Status -eq 'OK' } | "
        "Select-Object -ExpandProperty Name"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        return None
    if out.returncode != 0:
        return None
    names = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    return names or None


def _names_linux():
    """video4linux device names keyed by their /dev/videoN number."""
    found = {}
    for path in sorted(glob.glob("/sys/class/video4linux/video*")):
        match = re.search(r"video(\d+)$", path)
        if not match:
            continue
        try:
            with open(os.path.join(path, "name"), "r", encoding="utf-8", errors="replace") as handle:
                name = handle.read().strip()
        except OSError:
            continue
        if name:
            found[int(match.group(1))] = name
    return found


def list_camera_names(working_indices=None):
    """Return {camera_index: friendly_name} for whatever names the OS exposes.

    `working_indices` is the sorted list of indices that actually opened. It is
    used on Windows to decide whether an unordered fallback name list can be
    trusted: if the counts disagree, names are dropped rather than guessed, so
    the UI never shows a confidently wrong label.
    """
    if sys.platform.startswith("linux"):
        return _names_linux()

    if not sys.platform.startswith("win"):
        return {}

    names = _names_windows_pygrabber()
    trustworthy_order = names is not None

    if names is None:
        names = _names_windows_powershell()
        if names is None:
            return {}

    if trustworthy_order:
        return {idx: name for idx, name in enumerate(names)}

    # Fallback list has no dependable ordering. Only pair it up positionally
    # when the counts match exactly; otherwise show nothing.
    if working_indices is not None and len(working_indices) == len(names):
        return dict(zip(sorted(working_indices), names))
    return {}


def enumerate_cameras():
    """Return ({index: name}, authoritative).

    `authoritative` is True when the returned mapping *is* the list of cameras,
    so the caller does not need to confirm each index by opening it. That
    matters: opening and releasing every index in turn is slow, and on a flaky
    USB webcam it also leaves the device in a state where the next open can
    take ten seconds instead of four.

    It is False when no names could be resolved, or when the only available
    source has no dependable ordering - then the caller should probe.
    """
    if sys.platform.startswith("linux"):
        names = _names_linux()
        return names, bool(names)

    if sys.platform.startswith("win"):
        names = _names_windows_pygrabber()
        if names is not None:
            return {idx: name for idx, name in enumerate(names)}, True
        return {}, False

    return {}, False


def describe_camera(index, names):
    """Label for one index: the device name when known, else 'Camera <N>'."""
    name = (names or {}).get(index)
    if not name:
        return f"Camera {index}"
    # Duplicate names (two identical webcams) still need the index to be usable.
    if list((names or {}).values()).count(name) > 1:
        return f"{name} ({index})"
    return name


def preferred_backends(purpose="stream"):
    """Capture backends to try, best first. `0` means "let OpenCV choose".

    Media Foundation comes first on Windows. Webcams that advertise a
    frame-rate *range* rather than a fixed rate get pinned to the slow end of
    it by the DirectShow backend, and CAP_PROP_FPS will not move it - one USB
    webcam here delivers half the frame rate on DSHOW that it does on MSMF.
    With the HW-transform negotiation disabled above, MSMF also opens faster
    than DSHOW, so there is nothing left to trade off and `purpose` no longer
    changes the order.

    DirectShow stays as a fallback: the whole list is tried in turn, so a
    camera that only works on one backend is still found and still streams.
    """
    import cv2

    if sys.platform.startswith("win"):
        return [cv2.CAP_MSMF, cv2.CAP_DSHOW, 0]
    if sys.platform.startswith("linux"):
        return [cv2.CAP_V4L2, 0]
    return [0]


def open_capture(index, width=None, height=None, purpose="stream"):
    """Open a camera, trying each backend in turn and releasing failed attempts.

    Returns an opened VideoCapture, or None. Releasing the failed handles
    matters on Windows: a capture left dangling keeps the device claimed and
    makes the next open fail.
    """
    import cv2

    for backend in preferred_backends(purpose):
        cap = cv2.VideoCapture(index, backend) if backend else cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            continue

        # Ask the driver to queue as little as possible. Where it is honoured -
        # V4L2 on the Pi in particular - read() returns the newest frame rather
        # than the oldest one still sitting in the queue, which is the
        # difference between tracking now and tracking a moment ago. Ignored by
        # some backends, which is harmless.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if sys.platform.startswith("linux"):
            # USB webcams on Linux default to uncompressed YUYV, which at
            # 640x480 eats USB bandwidth and holds the frame rate down. MJPG
            # moves the decode onto the CPU but lets the camera run at its full
            # rate. This has to be set before the frame size on V4L2, and is
            # declined harmlessly by cameras that cannot do MJPG.
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        if width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return cap
    return None
