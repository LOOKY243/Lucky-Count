"""Screen capture via mss.

An ``mss`` instance is bound to the thread that created it, so ``ScreenCapture``
lazily builds its own and must be used from a single thread (the engine worker).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    import mss
except ImportError:  # pragma: no cover - surfaced by main.py's dependency check
    mss = None


def list_monitors() -> List[Dict[str, int]]:
    """Return mss monitor dicts. Index 0 is the virtual 'all monitors' screen."""
    if mss is None:
        return []
    with mss.mss() as sct:
        return [dict(m) for m in sct.monitors]


def describe_monitors() -> List[str]:
    out = []
    for i, m in enumerate(list_monitors()):
        label = "All monitors" if i == 0 else f"Monitor {i}"
        out.append(f"{label} — {m['width']}x{m['height']} @ ({m['left']}, {m['top']})")
    return out


class ScreenCapture:
    """Grabs BGR frames from a monitor or an arbitrary screen rectangle."""

    def __init__(self, monitor: int = 1, region: Optional[Sequence[int]] = None) -> None:
        self.monitor = monitor
        self.region = list(region) if region else None
        self._sct = None
        self._bbox: Optional[Dict[str, int]] = None

    # -- lifecycle -----------------------------------------------------

    def _ensure(self) -> None:
        if mss is None:
            raise RuntimeError("mss is not installed — run: pip install mss")
        if self._sct is None:
            self._sct = mss.mss()
        if self._bbox is None:
            self._bbox = self._resolve_bbox()

    def _resolve_bbox(self) -> Dict[str, int]:
        assert self._sct is not None
        monitors = self._sct.monitors
        if self.region and len(self.region) == 4:
            left, top, width, height = (int(v) for v in self.region)
            return {"left": left, "top": top,
                    "width": max(1, width), "height": max(1, height)}
        idx = self.monitor if 0 <= self.monitor < len(monitors) else 1
        return dict(monitors[idx])

    def configure(self, monitor: Optional[int] = None,
                  region: Optional[Sequence[int]] = None,
                  clear_region: bool = False) -> None:
        """Point the capture somewhere else; the bbox is recomputed on next grab."""
        if monitor is not None:
            self.monitor = monitor
        if clear_region:
            self.region = None
        elif region is not None:
            self.region = list(region)
        self._bbox = None

    def close(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None

    # -- grabbing ------------------------------------------------------

    @property
    def bbox(self) -> Dict[str, int]:
        self._ensure()
        assert self._bbox is not None
        return self._bbox

    def grab(self) -> np.ndarray:
        """Return the current frame as an HxWx3 BGR uint8 array."""
        self._ensure()
        assert self._sct is not None and self._bbox is not None
        shot = self._sct.grab(self._bbox)
        # mss hands back BGRA; drop alpha without copying the whole buffer twice.
        frame = np.asarray(shot, dtype=np.uint8)
        return np.ascontiguousarray(frame[:, :, :3])

    def __enter__(self) -> "ScreenCapture":
        self._ensure()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def grab_once(monitor: int = 1, region: Optional[Sequence[int]] = None) -> np.ndarray:
    """One-shot capture for UI code that just needs a still (trainer, previews)."""
    cap = ScreenCapture(monitor=monitor, region=region)
    try:
        return cap.grab()
    finally:
        cap.close()
