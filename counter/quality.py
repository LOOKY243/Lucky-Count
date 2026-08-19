"""Deciding whether a frame is worth reading at all.

A live-dealer table is a video stream of a real table, so a large share of
frames catch the dealer mid-motion and are smeared. Reading one of those is
worse than skipping it. It is not simply that few cards come back: a table that
reads as four cards when it holds thirteen looks exactly like a table whose
hands lost cards, and that is the signal the round ended. One blurred frame
could therefore bank the round early and free every card on it to be counted
again. Declining to read is always the safe answer, because the next frame is
along in a fraction of a second.

The measurement has to be independent of what is on the table, which rules out
asking how much fine detail a frame holds. A swept table is plainly in focus and
holds almost none -- on a wide land-based shot it measured 116 against 664 for
the same table with cards on it, less than a frame of that table caught
mid-deal. Gating on that reads every cleared table as unreadable, so the sweep
is never seen, so the round never ends, so the next round's cards can never be
counted. That is the failure this module exists to avoid, arrived at from the
other direction.

So sharpness is measured as a *ratio*: how much detail the frame loses when
deliberately blurred a little. A frame in focus has plenty to lose; one already
smeared has little. Because it is a ratio, an empty table in focus scores as
sharp as a full one -- measured 29.6 against 18.3, the empty table higher --
while every blurred frame measured fell below 12.6 whatever was on it.
"""

from __future__ import annotations

from collections import deque
from typing import Deque

import cv2
import numpy as np

MEASURE_WIDTH = 384     # frames are reduced to this before measuring
FEATURELESS = 0.5       # below this edge energy there is no focus to judge


def sharpness(frame_bgr: np.ndarray) -> float:
    """How much detail this frame would lose if blurred. Bigger is sharper.

    Deliberately a ratio, not a quantity, so that a frame holding little detail
    because there is little on the table does not read as out of focus.
    """
    height, width = frame_bgr.shape[:2]
    if width > MEASURE_WIDTH:
        scale = MEASURE_WIDTH / float(width)
        frame_bgr = cv2.resize(frame_bgr, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    detail = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    softened = float(cv2.Laplacian(cv2.GaussianBlur(gray, (5, 5), 0),
                                   cv2.CV_64F).var())
    if softened < FEATURELESS:
        # Nothing here to be in or out of focus: a cleared table on plain felt,
        # a blank region, a stream that has not started. That is a perfectly
        # good reading of an empty table and must be allowed through -- gating
        # it out means the sweep is never seen and the round never ends.
        return float("inf")
    return detail / softened


class SharpnessGate:
    """Rejects frames much blurrier than this table's normal.

    Keeps a rolling window of recent measurements and compares each new frame
    against a high percentile of it, so the reference tracks the table's sharp
    state rather than drifting down as blurred frames arrive.

    Two tests. A frame caught mid-motion keeps 0.55 to 0.63 of its own table's
    sharp reading, so `ratio` sits above that with room for a soft camera. The
    measurement is itself a ratio and so comparable between tables, which allows
    an absolute `floor` as well: every sharp frame measured scored 14.9 or
    better and every blurred one 12.6 or worse, so it sits in that gap and
    catches motion during the warmup, before any reference exists.
    """

    def __init__(self, ratio: float = 0.78, floor: float = 13.0,
                 window: int = 40, warmup: int = 6) -> None:
        self.ratio = ratio      # of this table's usual sharpness
        self.floor = floor      # absolute backstop, for the warmup
        self.warmup = warmup
        self.history: Deque[float] = deque(maxlen=window)
        self.skipped = 0
        self.last: float = 0.0
        self.reference: float = 0.0

    def reset(self) -> None:
        self.history.clear()
        self.skipped = 0
        self.last = 0.0
        self.reference = 0.0

    def accept(self, frame_bgr: np.ndarray) -> bool:
        """Is this frame sharp enough to read?"""
        value = sharpness(frame_bgr)
        self.last = value
        if not np.isfinite(value):
            # A featureless view says nothing about how sharp this table
            # usually is, so it is read but not learned from. Letting it into
            # the history would make the reference infinite and every later
            # frame fail against it.
            return True
        self.history.append(value)
        self.reference = float(np.percentile(self.history, 70))
        if value < self.floor:
            self.skipped += 1
            return False
        if len(self.history) < self.warmup or self.reference <= 0.0:
            return True          # nothing to compare against yet
        if value < self.ratio * self.reference:
            self.skipped += 1
            return False
        return True

    def describe(self) -> str:
        if self.reference <= 0:
            return "sharpness unknown"
        return (f"sharpness {self.last:.0f} of {self.reference:.0f} usual"
                f" ({self.skipped} blurred frames skipped)")
