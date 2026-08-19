"""Table fingerprinting: recognise *which* blackjack table is on screen.

A fingerprint has to be stable across everything that changes during play --
cards dealt, chips moved, bets and balances changing, players joining -- while
still separating one game provider's table from another's. Two properties do
most of the work:

* the **layout**, captured as a difference hash of the frame reduced to a tiny
  grid, which survives resolution changes because the frame is normalised first;
* the **palette**, captured as a coarse colour grid, since felt colour and
  furniture tone differ sharply between providers.

Transient objects are suppressed by taking the pixel-wise median across several
frames before hashing, so a card sitting on the felt for a second or two does
not end up in the signature.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

# Frames are normalised to this before hashing, which is what makes a
# fingerprint independent of the user's window size.
HASH_GRID = (9, 8)      # dHash: 9x8 greyscale -> 64 bits
COLOUR_GRID = (6, 6)    # 6x6x3 median colour -> 108 floats

# Below this combined distance two frames are the same table...
MATCH_THRESHOLD = 0.22
# ...and above this, confident enough to apply a profile without asking.
CONFIDENT_THRESHOLD = 0.12


@dataclass
class TableFingerprint:
    dhash: int
    colour: np.ndarray          # float32, COLOUR_GRID * 3, range 0..1
    aspect: float
    source_size: Optional[List[int]] = None   # [w, h] the sample came from
    frames: int = 1

    # -- serialisation ---------------------------------------------------

    def to_dict(self) -> Dict[str, object]:
        return {
            "dhash": f"{self.dhash:016x}",
            "colour": [round(float(v), 6) for v in self.colour.tolist()],
            "aspect": round(float(self.aspect), 6),
            "source_size": self.source_size,
            "frames": self.frames,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "TableFingerprint":
        return cls(
            dhash=int(str(raw["dhash"]), 16),
            colour=np.asarray(raw["colour"], dtype=np.float32),
            aspect=float(raw.get("aspect", 1.0)),
            source_size=raw.get("source_size"),  # type: ignore[arg-type]
            frames=int(raw.get("frames", 1)),
        )


def _dhash(gray: np.ndarray) -> int:
    w, h = HASH_GRID
    small = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return bits


def _colour_signature(bgr: np.ndarray) -> np.ndarray:
    small = cv2.resize(bgr, COLOUR_GRID, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    return (lab / 255.0).flatten()


def compute(frames: Sequence[np.ndarray]) -> TableFingerprint:
    """Fingerprint one or more BGR frames of the same table."""
    if not len(frames):
        raise ValueError("need at least one frame")
    ref = frames[0]
    h, w = ref.shape[:2]

    if len(frames) == 1:
        base = ref
    else:
        # Median across frames drops cards, chips and animation; whatever is
        # left is the table itself.
        target = (min(320, w), min(240, h))
        stack = np.stack([cv2.resize(f, target, interpolation=cv2.INTER_AREA)
                          for f in frames])
        base = np.median(stack, axis=0).astype(np.uint8)

    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    return TableFingerprint(
        dhash=_dhash(gray),
        colour=_colour_signature(base),
        aspect=w / float(max(1, h)),
        source_size=[int(w), int(h)],
        frames=len(frames),
    )


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def distance(a: TableFingerprint, b: TableFingerprint) -> float:
    """Combined 0..1 distance. Lower is more alike."""
    bits = HASH_GRID[1] * (HASH_GRID[0] - 1)
    structure = hamming(a.dhash, b.dhash) / float(bits)

    ca, cb = a.colour, b.colour
    if ca.shape != cb.shape:
        colour = 1.0
    else:
        colour = float(np.linalg.norm(ca - cb) / (np.sqrt(ca.size) + 1e-6))
        colour = min(1.0, colour * 3.0)

    # Aspect ratio is a weak signal, but a 4:3 table is never a 21:9 one.
    ratio = max(a.aspect, b.aspect) / max(1e-6, min(a.aspect, b.aspect))
    aspect_penalty = min(0.35, max(0.0, (ratio - 1.12)) * 0.9)

    return min(1.0, 0.55 * structure + 0.45 * colour + aspect_penalty)


def best_match(probe: TableFingerprint,
               candidates: Sequence["TableFingerprint"]) -> Optional[tuple]:
    """Return ``(index, distance)`` of the closest candidate, or None."""
    if not candidates:
        return None
    scored = [(i, distance(probe, c)) for i, c in enumerate(candidates)]
    scored.sort(key=lambda t: t[1])
    return scored[0]


def confidence(dist: float) -> float:
    """Map a distance onto a friendly 0..1 confidence for the UI."""
    if dist <= CONFIDENT_THRESHOLD:
        return 1.0 - (dist / CONFIDENT_THRESHOLD) * 0.15
    if dist >= MATCH_THRESHOLD:
        return max(0.0, 0.5 * (1.0 - (dist - MATCH_THRESHOLD) / 0.4))
    span = MATCH_THRESHOLD - CONFIDENT_THRESHOLD
    return 0.85 - ((dist - CONFIDENT_THRESHOLD) / span) * 0.3
