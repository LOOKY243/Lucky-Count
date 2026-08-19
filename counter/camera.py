"""Webcam capture, shaped like ScreenCapture so the engine cannot tell them apart.

Deliberately mirrors ``ScreenCapture``'s interface -- ``grab``, ``bbox``,
``configure``, ``close`` -- so the worker loop needs no special case for where
the pixels come from.
"""

from __future__ import annotations

import platform
import threading
from typing import Dict, List, Optional

import cv2
import numpy as np


def _preferred_backends() -> List[int]:
    """Backends worth trying, best first, for this platform."""
    system = platform.system()
    if system == "Windows":
        # DirectShow enumerates by index reliably; Media Foundation is the
        # modern default but is slower to open and sometimes refuses indices.
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    if system == "Darwin":
        return [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    return [cv2.CAP_V4L2, cv2.CAP_ANY]


def list_cameras(max_index: int = 5) -> List[Dict[str, object]]:
    """Probe for usable cameras. Slow, so call it once and cache the result."""
    found: List[Dict[str, object]] = []
    for index in range(max_index):
        for backend in _preferred_backends():
            capture = None
            try:
                capture = cv2.VideoCapture(index, backend)
                if not capture.isOpened():
                    continue
                ok, frame = capture.read()
                if not ok or frame is None:
                    continue
                found.append({
                    "index": index,
                    "backend": backend,
                    "width": int(frame.shape[1]),
                    "height": int(frame.shape[0]),
                })
                break
            except Exception:
                continue
            finally:
                if capture is not None:
                    capture.release()
    return found


def describe_cameras(cameras: Optional[List[Dict[str, object]]] = None) -> List[str]:
    cameras = list_cameras() if cameras is None else cameras
    return [f"Camera {c['index']} — {c['width']}×{c['height']}" for c in cameras]


class CameraCapture:
    """A webcam, presented with the same surface as ScreenCapture."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720,
                 backend: Optional[int] = None) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.backend = backend
        self._capture: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._last_error = ""

    # -- lifecycle -----------------------------------------------------

    def _open(self) -> cv2.VideoCapture:
        backends = [self.backend] if self.backend is not None else _preferred_backends()
        errors = []
        for backend in backends:
            try:
                capture = cv2.VideoCapture(self.index, backend)
                if capture.isOpened():
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    # A small buffer keeps the frame we read close to now;
                    # otherwise the reader falls seconds behind the table.
                    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    self.backend = backend
                    return capture
                capture.release()
            except Exception as exc:
                errors.append(str(exc))
        self._last_error = (f"could not open camera {self.index}"
                            + (f": {errors[0]}" if errors else ""))
        raise RuntimeError(self._last_error)

    def _ensure(self) -> cv2.VideoCapture:
        if self._capture is None:
            self._capture = self._open()
        return self._capture

    def close(self) -> None:
        with self._lock:
            if self._capture is not None:
                try:
                    self._capture.release()
                except Exception:
                    pass
                self._capture = None

    def configure(self, index: Optional[int] = None,
                  width: Optional[int] = None, height: Optional[int] = None,
                  **_ignored) -> None:
        """Point at a different device. Reopened on the next grab."""
        changed = False
        if index is not None and index != self.index:
            self.index, changed = index, True
        if width is not None and width != self.width:
            self.width, changed = width, True
        if height is not None and height != self.height:
            self.height, changed = height, True
        if changed:
            self.backend = None
            self.close()

    # -- grabbing ------------------------------------------------------

    @property
    def bbox(self) -> Dict[str, int]:
        """Frame extents, so window-masking maths works the same as on screen."""
        return {"left": 0, "top": 0, "width": self.width, "height": self.height}

    def grab(self) -> np.ndarray:
        with self._lock:
            capture = self._ensure()
            ok, frame = capture.read()
            if not ok or frame is None:
                # A single dropped frame is normal; a dead device is not.
                self.close()
                raise RuntimeError(f"camera {self.index} returned no frame")
            self.width = int(frame.shape[1])
            self.height = int(frame.shape[0])
            return frame

    def __enter__(self) -> "CameraCapture":
        self._ensure()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
