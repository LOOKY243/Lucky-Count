"""Table state and the round bookkeeping that turns it into a count.

This replaces per-frame glyph tracking with something much harder to get wrong.
Instead of watching individual glyphs and guessing which are new, a reader
reports the **whole table** each time it looks -- every hand and the cards in
it -- and the count is derived by diffing successive readings.

Why that is more reliable:

* A card cannot be counted twice. Each hand is an append-only list within a
  round, so only the cards past the ones already counted are ever added.
* A misread self-corrects. Because every reading restates the entire hand, a
  rank that was read wrongly once is fixed on the next look and the running
  count is adjusted, rather than being wrong for the rest of the shoe.
* Round boundaries are explicit. A hand that shrinks, or a table that empties,
  ends the round -- no guessing from frame timing.

None of this depends on how the state was obtained, so it is testable without a
screen or a model behind it.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .counting import RANKS, tag_for

# A card present but unreadable: a face-down hole card, or one the reader could
# not make out. Never counted, but it holds its place so the rest still line up.
UNKNOWN = "?"

DEALER = "dealer"


def normalise_rank(raw: object) -> Optional[str]:
    """Coerce whatever a reader produced into a rank, or None if it is junk."""
    if raw is None:
        return None
    text = str(raw).strip().upper()
    if not text:
        return None
    if text in ("?", "X", "HIDDEN", "FACEDOWN", "FACE-DOWN", "BACK", "UNKNOWN"):
        return UNKNOWN
    if text in ("T", "TEN"):
        return "10"
    if text in ("JACK",):
        return "J"
    if text in ("QUEEN",):
        return "Q"
    if text in ("KING",):
        return "K"
    if text in ("ACE", "A1"):
        return "A"
    if text in RANKS:
        return text
    # "10♥", "K of spades", "5s" -> take the leading rank token
    if text.startswith("10"):
        return "10"
    if text[0] in "23456789":
        return text[0]
    if text[0] in "JQKA":
        return text[0]
    return None


@dataclass
class Hand:
    """One hand on the table and the ranks currently showing in it."""

    key: str                                  # "dealer", "player-1", ...
    cards: List[str] = field(default_factory=list)

    @property
    def visible(self) -> List[str]:
        return [c for c in self.cards if c != UNKNOWN]


@dataclass
class TableState:
    """Everything a reader saw in one look at the table."""

    hands: List[Hand] = field(default_factory=list)
    ok: bool = True                # False when the read failed entirely
    note: str = ""
    ts: float = field(default_factory=time.time)

    @property
    def total_cards(self) -> int:
        return sum(len(h.cards) for h in self.hands)

    @property
    def is_empty(self) -> bool:
        return self.total_cards == 0

    def by_key(self) -> Dict[str, List[str]]:
        return {h.key: list(h.cards) for h in self.hands}

    def describe(self) -> str:
        if self.is_empty:
            return "table empty"
        return "  ".join(f"{h.key}: {' '.join(h.cards) or '—'}" for h in self.hands)

    # -- reading the situation -------------------------------------------

    @property
    def dealer(self) -> Optional[Hand]:
        return next((h for h in self.hands if h.key == DEALER), None)

    @property
    def player_hands(self) -> List[Hand]:
        return [h for h in self.hands if h.key != DEALER]

    @property
    def dealer_upcard(self) -> Optional[str]:
        """The dealer's single face-up card, or None if that is not the
        situation -- no dealer hand, or the dealer is already drawing."""
        hand = self.dealer
        if hand is None:
            return None
        showing = hand.visible
        return showing[0] if len(showing) == 1 else None

    @property
    def awaiting_player(self) -> bool:
        """True when the player still has a decision to make.

        The dealer showing exactly one card is the whole tell: before that
        nothing is dealt, after it the dealer is drawing and the player is done.
        """
        return self.dealer_upcard is not None and any(
            len(h.visible) >= 2 for h in self.player_hands)


@dataclass
class CountDelta:
    """What one state reading changed about the count."""

    added: List[str] = field(default_factory=list)
    # (was, now) pairs where an earlier reading is now known to be wrong.
    corrected: List[Tuple[str, str]] = field(default_factory=list)
    round_ended: bool = False

    @property
    def tag_change(self) -> float:
        delta = sum(tag_for(r) for r in self.added)
        for was, now in self.corrected:
            delta += tag_for(now) - tag_for(was)
        return delta

    @property
    def is_empty(self) -> bool:
        return not self.added and not self.corrected


class RoundBook:
    """Diffs successive table states into cards to count.

    Holds only what is needed to answer "which of these have I already
    counted": the ranks accepted so far in the current round, as a whole-table
    multiset rather than per hand. A split moves a card between hands without
    anything being dealt, and only a multiset sees that for what it is; per-hand
    bookkeeping counted the moved card twice.

    Three settings shape how forgiving the diff is.

    confirm_reads is how many readings must show a card before it counts. 1 is
    right for a rendered table, where a second agreeing reading only loses
    cards whose stage of the deal was read once, and does not reduce drift
    anyway because the diff undoes a bad reading as soon as the next disagrees.

    settle_reads is how many readings must agree the table shrank or cleared
    before the round is banked. On screen 1 is right: pixels do not flicker, so
    a hand that got smaller really was cleared. Through a camera it is not, and
    ending a round on one bad frame frees every card on the table to be counted
    again the moment it reappears.

    filmed says the cards are real ones being watched through constant
    occlusion: dealers' arms cross the felt, chips sit over card corners,
    players reach in. A card that stops being visible has almost certainly not
    moved, so two rules that are right for a rendered table are wrong here. A
    hand that got smaller does not mean a fresh deal, and a card that vanished
    does not mean the earlier reading was wrong. Under this flag a round only
    accumulates: cards are counted once each as they appear, disappearance is
    ignored, and the round ends only when the whole table is seen empty, which
    on a live table happens every round anyway when the dealer sweeps.
    """

    def __init__(self, confirm_reads: int = 1, settle_reads: int = 1,
                 filmed: bool = False) -> None:
        self.emitted: "Counter[str]" = Counter()   # counted so far this round
        self.previous: "Counter[str]" = Counter()  # the last reading
        self.hand_sizes: Dict[str, int] = {}       # only used to spot a new deal
        self.confirm_reads = max(1, int(confirm_reads))
        self.settle_reads = max(1, int(settle_reads))
        self.filmed = bool(filmed)
        # Filmed mode: rank -> how many readings showed each number of copies,
        # and the most cards seen face up at once, both this round.
        self._pending: Dict[str, "Counter[int]"] = {}
        self._max_cards = 0
        self._totals: "Counter[int]" = Counter()
        self._totals = Counter()
        self._empty_streak = 0
        self._shrink_streak = 0
        self.rounds = 0
        self.reads = 0
        self.last_state: Optional[TableState] = None

    # -- lifecycle -----------------------------------------------------

    def end_round(self) -> None:
        """Bank the current round. Its cards stay counted; the seats are freed."""
        if self.emitted or self.hand_sizes:
            self.rounds += 1
        self.emitted = Counter()
        self.previous = Counter()
        self.hand_sizes = {}
        self._pending = {}
        self._max_cards = 0
        self._empty_streak = 0
        self._shrink_streak = 0

    def reset(self) -> None:
        self.emitted = Counter()
        self.previous = Counter()
        self.hand_sizes = {}
        self._pending = {}
        self._max_cards = 0
        self._totals = Counter()
        self.rounds = 0
        self.reads = 0
        self.last_state = None

    # -- the diff ------------------------------------------------------

    def update(self, state: TableState) -> CountDelta:
        """Fold one reading into the book and report what it changed."""
        delta = CountDelta()
        if not state.ok:
            return delta
        self.reads += 1
        self.last_state = state

        sizes = {h.key: len(h.cards) for h in state.hands}
        current = Counter(c for h in state.hands for c in h.cards if c != UNKNOWN)

        # An empty table ends the round outright. Whatever was showing on the
        # last reading is committed first, so a card dealt right before the
        # clear is not lost to the confirmation rule.
        if state.is_empty:
            if self.emitted or self.hand_sizes:
                self._empty_streak += 1
                if self._empty_streak < self.settle_reads:
                    return delta          # probably a blink, not a sweep
                self._commit(self.previous, delta)
                self.end_round()
                delta.round_ended = True
            return delta
        self._empty_streak = 0

        # A hand that lost cards, or disappeared, means the table was cleared
        # and re-dealt: a hand only ever grows while a round is in play. This
        # is the round signal; the multiset below is only for what to count.
        new_deal = (not self.filmed
                    and any(sizes.get(key, 0) < previous
                            for key, previous in self.hand_sizes.items()))
        if new_deal:
            self._shrink_streak += 1
            if self._shrink_streak < self.settle_reads:
                # Discard the reading rather than act on it: if a card was
                # merely missed this frame, the next one restores it and
                # nothing was lost. Counting from a hand known to be
                # incomplete is what must not happen.
                return delta
            self._commit(self.previous, delta)
            self.end_round()
            delta.round_ended = True
        else:
            self._shrink_streak = 0

        if self.filmed:
            self._commit_filmed(current, delta)
        else:
            # A card counts once two consecutive readings agree it is there,
            # which discards a single bad reading before it reaches the count.
            confirmed = (current if self.confirm_reads <= 1
                         else (current & self.previous))
            self._commit(confirmed, delta, live=current)

        self.previous = current.copy()
        self.hand_sizes = sizes
        return delta

    def _commit_filmed(self, current: "Counter[str]", delta: CountDelta) -> None:
        """Count what this round has now shown enough times to believe.

        The round only ever accumulates, so the question per rank is whether
        the table has more of it than has been counted. Agreement is gathered
        across the whole round rather than from consecutive frames: a card sits
        behind the dealer's arm for a second at a time, and demanding two
        readings in a row would simply lose it.
        """
        for rank, count in current.items():
            if count > 0:
                self._pending.setdefault(rank, Counter())[count] += 1
        # Nothing can have been dealt that was never on the table, so the most
        # cards seen face up at once caps the round -- which is what stops a
        # card read as a 5 in some frames and a 6 in others counting as both.
        # Corroborated like the ranks, so one bad frame cannot raise it.
        self._totals[sum(current.values())] += 1
        for total in sorted(self._totals, reverse=True):
            if sum(c for t, c in self._totals.items()
                   if t >= total) >= self.confirm_reads:
                self._max_cards = max(self._max_cards, total)
                break

        wanted: Dict[str, int] = {}
        for rank, seen in self._pending.items():
            # The most copies of this rank the table has shown at least
            # ``confirm_reads`` times. Support is counted for "at least m", so
            # a frame that revealed three of a rank still corroborates two --
            # which matters, because occlusion makes the visible number wander
            # and demanding the identical figure twice never settles.
            confirmed = 0
            for m in sorted(seen, reverse=True):
                if sum(c for k, c in seen.items() if k >= m) >= self.confirm_reads:
                    confirmed = m
                    break
            if confirmed > self.emitted[rank]:
                wanted[rank] = confirmed

        # Best-attested ranks claim the places first, so when two readings of
        # one card compete the one seen more often is the one counted.
        for rank in sorted(wanted, key=lambda r: -sum(self._pending[r].values())):
            while (self.emitted[rank] < wanted[rank]
                   and sum(self.emitted.values()) < self._max_cards):
                delta.added.append(rank)
                self.emitted[rank] += 1

    def _commit(self, confirmed: "Counter[str]", delta: CountDelta,
                live: Optional["Counter[str]"] = None) -> None:
        """Move newly confirmed cards into the count, reconciling corrections."""
        if live is None:
            live = confirmed
        additions = confirmed - self.emitted
        # Something already counted is no longer on the table at all: the
        # earlier reading of it was wrong. Except on a filmed table, where it
        # is far more likely to be behind the dealer's hand -- so there the
        # round is a high-water mark and nothing is ever revised away.
        removals = Counter() if self.filmed else (self.emitted - live)

        if removals:
            gone = sorted(removals.elements())
            arrived = sorted(additions.elements())
            paired = min(len(gone), len(arrived))
            for i in range(paired):
                delta.corrected.append((gone[i], arrived[i]))
                self.emitted[gone[i]] -= 1
                self.emitted[arrived[i]] += 1
            for rank in arrived[paired:]:
                delta.added.append(rank)
                self.emitted[rank] += 1
            self.emitted += Counter()      # drop any zero entries
        else:
            for rank in additions.elements():
                delta.added.append(rank)
                self.emitted[rank] += 1

    # -- introspection --------------------------------------------------

    @property
    def cards_this_round(self) -> int:
        return sum(self.emitted.values())

    def debug(self) -> Dict[str, object]:
        return {
            "rounds": self.rounds,
            "reads": self.reads,
            "this_round": " ".join(sorted(self.emitted.elements())),
        }


def state_from_payload(payload: object) -> TableState:
    """Build a TableState from a reader's decoded JSON, defensively.

    Anything unexpected is dropped rather than raising: a malformed reading
    should cost one look, not the session.
    """
    if not isinstance(payload, dict):
        return TableState(ok=False, note="reader returned a non-object")

    raw_hands = payload.get("hands")
    if not isinstance(raw_hands, list):
        return TableState(ok=False, note="reader returned no hands array")

    hands: List[Hand] = []
    seats: Dict[str, int] = {}
    for item in raw_hands:
        if not isinstance(item, dict):
            continue
        who = str(item.get("who", "player")).strip().lower()
        who = DEALER if who.startswith("d") else "player"
        raw_cards = item.get("cards")
        if not isinstance(raw_cards, list):
            continue
        cards = [r for r in (normalise_rank(c) for c in raw_cards) if r]
        if who == DEALER:
            key = DEALER
        else:
            seat = item.get("seat")
            if isinstance(seat, (int, float)):
                key = f"player-{int(seat)}"
            else:
                seats["player"] = seats.get("player", 0) + 1
                key = f"player-{seats['player']}"
        # Merge duplicates rather than letting two entries fight over one key.
        existing = next((h for h in hands if h.key == key), None)
        if existing is not None:
            existing.cards.extend(cards)
        else:
            hands.append(Hand(key=key, cards=cards))

    return TableState(hands=hands, ok=True)
