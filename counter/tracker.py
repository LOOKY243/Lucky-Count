"""Temporal filtering: turn per-frame detections into count-once card events.

A dealt card sits on screen for hundreds of frames, so the detector reports it
over and over. This module keeps a track per on-screen glyph and emits exactly
one event per physical card:

* a track must be seen in ``min_hits`` consecutive frames before it counts,
  which throws away single-frame misreads;
* the winning rank is decided by majority vote across those frames;
* a track that vanishes goes into a short-lived *retired* memory, so a card
  that flickers out and back does not count twice;
* when the table empties, everything is cleared and the next round's cards --
  which land in the very same screen positions -- are free to count again.
"""

from __future__ import annotations

import itertools
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .config import TrackConfig
from .detection import Detection

_ids = itertools.count(1)


@dataclass
class Track:
    id: int
    rank: str
    cx: float
    cy: float
    w: int
    h: int
    votes: Counter = field(default_factory=Counter)
    red_votes: Counter = field(default_factory=Counter)
    hits: int = 0
    misses: int = 0
    counted: bool = False
    best_score: float = 0.0
    first_seen: float = field(default_factory=time.time)

    def winning_rank(self) -> str:
        return self.votes.most_common(1)[0][0] if self.votes else self.rank

    def winning_red(self) -> Optional[bool]:
        if not self.red_votes:
            return None
        top, n = self.red_votes.most_common(1)[0]
        total = sum(self.red_votes.values())
        return top if n / max(1, total) >= 0.6 else None


@dataclass
class CardEvent:
    rank: str
    is_red: Optional[bool]
    x: int
    y: int
    score: float
    ts: float = field(default_factory=time.time)
    track_id: int = 0


@dataclass
class RetiredSlot:
    rank: str
    cx: float
    cy: float
    counted: bool
    ttl: int


class CardTracker:
    def __init__(self, cfg: Optional[TrackConfig] = None) -> None:
        self.cfg = cfg or TrackConfig()
        self.tracks: List[Track] = []
        self.retired: List[RetiredSlot] = []
        self.empty_frames = 0
        self.rounds = 0
        self.frames = 0
        # Most cards seen at once this round. The count only grows within a
        # round, so a fall means the table was cleared and re-dealt.
        self.round_peak = 0
        self.drop_frames = 0
        self.last_round_reset = time.time()

    # -- lifecycle -----------------------------------------------------

    def reset_round(self, remember: bool = True) -> None:
        """Free the table positions so the next round can be counted.

        Live tracks are *retired* rather than discarded. That distinction is
        what makes an early reset safe: if the cards were only briefly lost --
        an animation, a dropped frame -- they come back, match their retired
        slot by rank and position, inherit "already counted" and are not counted
        twice. A genuinely new round deals different ranks, which match no
        retired slot and count normally.

        ``remember=False`` wipes that memory, for when the user asserts a new
        round by hand.
        """
        if self.tracks or self.retired:
            self.rounds += 1
        if remember:
            for t in self.tracks:
                self.retired.append(RetiredSlot(
                    rank=t.winning_rank(), cx=t.cx, cy=t.cy,
                    counted=t.counted, ttl=self.cfg.retire_cooldown))
        else:
            self.retired.clear()
        self.tracks.clear()
        self.empty_frames = 0
        self.round_peak = 0
        self.drop_frames = 0
        self.last_round_reset = time.time()

    def reset_all(self) -> None:
        self.tracks.clear()
        self.retired.clear()
        self.empty_frames = 0
        self.rounds = 0
        self.frames = 0

    # -- per frame -----------------------------------------------------

    def update(self, detections: Sequence[Detection]) -> List[CardEvent]:
        """Feed one frame of detections; return cards that just became certain."""
        self.frames += 1
        cfg = self.cfg

        if not detections:
            self.empty_frames += 1
            for t in self.tracks:
                t.misses += 1
            self._retire_stale()
            n = self.empty_frames
            if n == cfg.empty_frames_to_reset_round:
                # Might be a new round, might be one dropped frame. Free the
                # positions but keep the memory in case those exact cards come
                # straight back.
                self.reset_round(remember=True)
                self.empty_frames = n
            elif n >= cfg.empty_frames_to_reset_round + cfg.forget_after_empty_frames:
                # Still empty: the table really was cleared, so the next deal
                # must count even if it repeats a rank in the same seat.
                self.retired.clear()
            return []

        self.empty_frames = 0

        # A hand only ever grows: cards are added, never taken away. So a drop
        # in the number of cards on the table means the previous round was
        # cleared and a new one dealt -- which has to free the positions even
        # though the table was never seen completely empty. Without this, a game
        # that deals the next hand immediately silently stops counting.
        visible = len(detections)
        if visible > self.round_peak:
            self.round_peak = visible
            self.drop_frames = 0
        elif visible < self.round_peak:
            self.drop_frames += 1
            if self.drop_frames >= cfg.drop_frames_to_reset_round:
                # Cards are still on the table, just fewer of them, and a hand
                # never shrinks -- so the round is over. A fall of two or more
                # is unambiguous, so the seats forget entirely; a fall of one
                # could still be a single glyph dropping out, so that case keeps
                # its memory and relies on the rank differing to count.
                self.reset_round(remember=visible > self.round_peak - 2)
                self.round_peak = visible
        else:
            self.drop_frames = 0

        radius_sq = float(cfg.match_radius) ** 2
        unmatched_tracks = set(range(len(self.tracks)))
        matched_pairs: List[Tuple[int, Detection]] = []
        leftovers: List[Detection] = []

        # Strongest detections claim their track first.
        for det in sorted(detections, key=lambda d: d.score, reverse=True):
            best_idx, best_dist = None, radius_sq
            for idx in unmatched_tracks:
                t = self.tracks[idx]
                same_rank = t.winning_rank() == det.rank
                # A position whose card has already been counted may only be
                # re-matched by that same rank. A different rank in that seat is
                # a different card -- the next round's -- and must start its own
                # track, or it is absorbed into the old one and never counted.
                if t.counted and not same_rank:
                    continue
                dist = (t.cx - det.cx) ** 2 + (t.cy - det.cy) ** 2
                # Prefer a same-rank track when two sit close together.
                if not same_rank:
                    dist *= 1.6
                if dist < best_dist:
                    best_idx, best_dist = idx, dist
            if best_idx is None:
                leftovers.append(det)
            else:
                unmatched_tracks.discard(best_idx)
                matched_pairs.append((best_idx, det))

        for idx, det in matched_pairs:
            t = self.tracks[idx]
            t.hits += 1
            t.misses = 0
            # Ease the position along so a sliding deal animation stays one track.
            t.cx += (det.cx - t.cx) * 0.4
            t.cy += (det.cy - t.cy) * 0.4
            t.w, t.h = det.w, det.h
            t.votes[det.rank] += 1
            if det.is_red is not None:
                t.red_votes[det.is_red] += 1
            t.best_score = max(t.best_score, det.score)

        for idx in unmatched_tracks:
            self.tracks[idx].misses += 1

        for det in leftovers:
            self._spawn(det)

        events = self._promote()
        self._retire_stale()
        return events

    # -- internals -----------------------------------------------------

    def _spawn(self, det: Detection) -> None:
        """Create a track, inheriting 'already counted' from a retired slot."""
        counted = False
        radius_sq = float(self.cfg.match_radius * 1.5) ** 2
        for slot in self.retired:
            if slot.rank != det.rank:
                continue
            if (slot.cx - det.cx) ** 2 + (slot.cy - det.cy) ** 2 <= radius_sq:
                counted = slot.counted
                break
        t = Track(id=next(_ids), rank=det.rank, cx=det.cx, cy=det.cy,
                  w=det.w, h=det.h, hits=1, counted=counted,
                  best_score=det.score)
        t.votes[det.rank] += 1
        if det.is_red is not None:
            t.red_votes[det.is_red] += 1
        self.tracks.append(t)

    def _promote(self) -> List[CardEvent]:
        events: List[CardEvent] = []
        for t in self.tracks:
            if t.counted or t.hits < self.cfg.min_hits:
                continue
            rank = t.winning_rank()
            # Require the majority rank to actually be a majority.
            if t.votes[rank] < max(2, int(self.cfg.min_hits * 0.6)):
                continue
            t.counted = True
            t.rank = rank
            events.append(CardEvent(
                rank=rank, is_red=t.winning_red(),
                x=int(t.cx), y=int(t.cy),
                score=t.best_score, track_id=t.id,
            ))
        return events

    def _retire_stale(self) -> None:
        alive: List[Track] = []
        for t in self.tracks:
            if t.misses > self.cfg.max_misses:
                self.retired.append(RetiredSlot(
                    rank=t.winning_rank(), cx=t.cx, cy=t.cy,
                    counted=t.counted, ttl=self.cfg.retire_cooldown))
            else:
                alive.append(t)
        self.tracks = alive

        for slot in self.retired:
            slot.ttl -= 1
        self.retired = [s for s in self.retired if s.ttl > 0]

    # -- introspection -------------------------------------------------

    @property
    def visible(self) -> int:
        return sum(1 for t in self.tracks if t.misses == 0)

    def debug_state(self) -> Dict[str, int]:
        return {
            "tracks": len(self.tracks),
            "visible": self.visible,
            "counted": sum(1 for t in self.tracks if t.counted),
            "retired": len(self.retired),
            "rounds": self.rounds,
            "frames": self.frames,
        }
