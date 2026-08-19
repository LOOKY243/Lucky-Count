"""Hi-Lo counting, shoe state, and bet sizing.

Pure logic -- no OpenCV, no Qt. Everything here is unit-testable on its own.

Hi-Lo only, deliberately. It is the system the product is built around, it has
the best accuracy-to-effort ratio of the balanced counts, and every index play
in ``strategy`` is defined against Hi-Lo true counts. Carrying half a dozen
alternative tag sets meant carrying alternative true-count rules, ace side
counts and unbalanced pivots along with them -- all of it untestable against
the one thing that ships.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

RANKS: List[str] = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]

# Hand value of each rank; the ace is 11 here and softness is handled elsewhere.
RANK_VALUE: Dict[str, int] = {
    "A": 11, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6,
    "7": 7, "8": 8, "9": 9, "10": 10, "J": 10, "Q": 10, "K": 10,
}


# Hi-Lo tags. Low cards leaving the shoe push the count positive: what is left
# behind is richer in tens and aces, which favours the player.
HI_LO_TAGS: Dict[str, float] = {
    "2": 1.0, "3": 1.0, "4": 1.0, "5": 1.0, "6": 1.0,        # +1
    "7": 0.0, "8": 0.0, "9": 0.0,                             #  0
    "10": -1.0, "J": -1.0, "Q": -1.0, "K": -1.0, "A": -1.0,  # -1
}

SYSTEM_NAME = "Hi-Lo"


def tag_for(rank: str) -> float:
    """Hi-Lo point value of a rank. Unknown ranks count as neutral."""
    return HI_LO_TAGS.get(rank, 0.0)




@dataclass
class CountSnapshot:
    """Everything the UI needs to render, computed in one shot."""

    running_count: float
    true_count: float
    cards_seen: int
    total_cards: int
    cards_remaining: int
    decks_remaining: float
    penetration: float           # 0..1 fraction of the shoe dealt
    aces_seen: int
    aces_remaining: int
    advantage_pct: float         # estimated player edge, in percent
    bet_units: int
    bet_amount: float
    rank_counts: Dict[str, int] = field(default_factory=dict)
    shoe_exhausted: bool = False


@dataclass
class BetRamp:
    """Linear bet ramp: units grow with the true count and clamp at a ceiling."""

    unit_size: float = 25.0
    min_units: int = 1
    max_units: int = 12
    spread_start_tc: float = 1.0   # true count at which we leave the minimum bet
    units_per_tc: float = 2.0      # additional units per point of true count
    wong_out_below: Optional[float] = None  # sit out below this TC (None = never)

    def units_for(self, true_count: float) -> int:
        raw = self.min_units + (true_count - self.spread_start_tc) * self.units_per_tc
        return int(max(self.min_units, min(self.max_units, round(raw))))

    def table(self, lo: int = -3, hi: int = 7) -> List[tuple]:
        """Preview rows of ``(true_count, units, amount)`` for the UI."""
        rows = []
        for tc in range(lo, hi + 1):
            u = self.units_for(float(tc))
            sit_out = self.wong_out_below is not None and tc < self.wong_out_below
            rows.append((tc, 0 if sit_out else u, 0.0 if sit_out else u * self.unit_size))
        return rows


class Shoe:
    """Tracks which cards have come out and produces the count snapshot."""

    def __init__(
        self,
        decks: float = 6.0,
        ramp: Optional[BetRamp] = None,
        base_edge_pct: float = -0.5,
        edge_per_tc_pct: float = 0.5,
        true_count_rounding: str = "quarter",
    ) -> None:
        self.decks = float(decks)
        self.ramp = ramp or BetRamp()
        self.base_edge_pct = base_edge_pct
        self.edge_per_tc_pct = edge_per_tc_pct
        self.true_count_rounding = true_count_rounding
        self.history: List[tuple] = []   # (rank, is_red, tag) in dealing order
        self.rank_counts: Dict[str, int] = {r: 0 for r in RANKS}
        self._running = 0.0

    # -- configuration -------------------------------------------------

    def set_decks(self, decks: float) -> None:
        """Change deck count. Only the true count depends on it, so the running
        count and the cards already seen carry over untouched."""
        self.decks = float(decks)

    # -- card flow -----------------------------------------------------

    def add_card(self, rank: str, is_red: Optional[bool] = None) -> float:
        """Record a card. Returns the tag applied."""
        if rank not in self.rank_counts:
            raise KeyError(f"unknown rank: {rank}")
        tag = tag_for(rank)
        self._running += tag
        self.rank_counts[rank] += 1
        self.history.append((rank, is_red, tag))
        return tag

    def remove_card(self, rank: str) -> bool:
        """Take back one card of this rank, wherever it was seen.

        Used when a reading is later corrected: the wrong rank is removed and
        the right one added, so a momentary misread does not stay in the count.
        """
        if self.rank_counts.get(rank, 0) <= 0:
            return False
        for i in range(len(self.history) - 1, -1, -1):
            if self.history[i][0] == rank:
                _r, _red, tag = self.history.pop(i)
                self._running -= tag
                self.rank_counts[rank] -= 1
                return True
        return False

    def undo(self) -> Optional[str]:
        """Remove the most recent card. Returns its rank, or None if empty."""
        if not self.history:
            return None
        rank, _is_red, tag = self.history.pop()
        self._running -= tag
        self.rank_counts[rank] = max(0, self.rank_counts[rank] - 1)
        return rank

    def reset(self) -> None:
        """New shoe: clear everything back to the initial running count."""
        self.history.clear()
        self.rank_counts = {r: 0 for r in RANKS}
        self._running = 0.0

    # -- derived numbers -----------------------------------------------

    @property
    def total_cards(self) -> int:
        return int(round(self.decks * 52))

    @property
    def cards_seen(self) -> int:
        return len(self.history)

    @property
    def cards_remaining(self) -> int:
        return max(0, self.total_cards - self.cards_seen)

    @property
    def decks_remaining(self) -> float:
        # Never divide by less than a quarter deck; the true count explodes
        # into nonsense at the very end of a shoe otherwise.
        return max(0.25, self.decks - self.cards_seen / 52.0)

    @property
    def running_count(self) -> float:
        return self._running

    def _round_tc(self, tc: float) -> float:
        mode = self.true_count_rounding
        if mode == "floor":
            return math.floor(tc) if tc >= 0 else -math.floor(-tc)
        if mode == "half":
            return round(tc * 2) / 2
        if mode == "quarter":
            return round(tc * 4) / 4
        return round(tc, 2)

    @property
    def true_count(self) -> float:
        """Running count per deck still behind the cut. This is the number that
        drives betting and every index play."""
        return self._round_tc(self._running / self.decks_remaining)

    @property
    def aces_seen(self) -> int:
        return self.rank_counts["A"]

    @property
    def aces_remaining(self) -> int:
        return max(0, int(round(self.decks * 4)) - self.aces_seen)

    @property
    def penetration(self) -> float:
        return min(1.0, self.cards_seen / max(1, self.total_cards))

    @property
    def advantage_pct(self) -> float:
        return self.base_edge_pct + self.true_count * self.edge_per_tc_pct

    def snapshot(self) -> CountSnapshot:
        tc = self.true_count
        units = self.ramp.units_for(tc)
        sitting_out = (self.ramp.wong_out_below is not None
                       and tc < self.ramp.wong_out_below)
        if sitting_out:
            units = 0
        return CountSnapshot(
            running_count=self._running,
            true_count=tc,
            cards_seen=self.cards_seen,
            total_cards=self.total_cards,
            cards_remaining=self.cards_remaining,
            decks_remaining=round(self.decks_remaining, 2),
            penetration=self.penetration,
            aces_seen=self.aces_seen,
            aces_remaining=self.aces_remaining,
            advantage_pct=self.advantage_pct,
            bet_units=units,
            bet_amount=units * self.ramp.unit_size,
            rank_counts=dict(self.rank_counts),
            shoe_exhausted=self.cards_remaining <= 0,
        )
