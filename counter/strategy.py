"""Basic strategy plus count-based index plays.

The tables below are multi-deck (4-8) basic strategy. Deviations are the
Illustrious 18 and Fab 4, whose indices are defined for **Hi-Lo true counts** --
using them with another counting system is not meaningful, so ``advise`` only
applies them when the caller says the system is Hi-Lo.

Cell codes
    H  hit
    S  stand
    D  double, else hit
    V  double, else stand
    P  split
    Y  split if double-after-split is allowed, else fall back to the hard total
    R  surrender, else hit
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .counting import RANK_VALUE

# Dealer upcard column order.
UPCARDS: List[str] = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "A"]

HARD: Dict[int, str] = {
    5:  "HHHHHHHHHH",
    6:  "HHHHHHHHHH",
    7:  "HHHHHHHHHH",
    8:  "HHHHHHHHHH",
    9:  "HDDDDHHHHH",
    10: "DDDDDDDDHH",
    11: "DDDDDDDDDH",
    12: "HHSSSHHHHH",
    13: "SSSSSHHHHH",
    14: "SSSSSHHHHH",
    15: "SSSSSHHHRH",
    16: "SSSSSHHRRR",
    17: "SSSSSSSSSS",
    18: "SSSSSSSSSS",
    19: "SSSSSSSSSS",
    20: "SSSSSSSSSS",
    21: "SSSSSSSSSS",
}

SOFT: Dict[int, str] = {
    13: "HHHDDHHHHH",
    14: "HHHDDHHHHH",
    15: "HHDDDHHHHH",
    16: "HHDDDHHHHH",
    17: "HDDDDHHHHH",
    18: "SVVVVSSHHH",
    19: "SSSSSSSSSS",
    20: "SSSSSSSSSS",
    21: "SSSSSSSSSS",
}

PAIRS: Dict[str, str] = {
    "A":  "PPPPPPPPPP",
    "10": "SSSSSSSSSS",
    "9":  "PPPPPSPPSS",
    "8":  "PPPPPPPPPP",
    "7":  "PPPPPPHHHH",
    "6":  "YPPPPHHHHH",
    "5":  "DDDDDDDDHH",   # never split fives; play them as a hard ten
    "4":  "HHHYYHHHHH",
    "3":  "YYPPPPHHHH",
    "2":  "YYPPPPHHHH",
}

# Cells that change when the dealer hits soft 17.
H17_OVERRIDES: List[Tuple[str, object, str, str]] = [
    ("hard", 11, "A", "D"),
    ("hard", 15, "A", "R"),
    ("hard", 17, "A", "R"),
    ("soft", 18, "2", "V"),
    ("soft", 19, "6", "V"),
    ("pair", "8", "A", "R"),
]

ACTION_NAMES = {
    "H": "Hit", "S": "Stand", "D": "Double", "V": "Double",
    "P": "Split", "R": "Surrender",
}


@dataclass
class Rules:
    decks: float = 6.0
    hits_soft_17: bool = False
    das: bool = True
    surrender: bool = True


@dataclass
class Deviation:
    """An index play: take ``action`` when the true count reaches ``index``."""

    kind: str              # "hard" | "soft" | "pair" | "insurance"
    key: object            # total, or pair rank, or None for insurance
    upcard: str
    index: float
    action: str            # code applied at or above the index
    label: str


# Illustrious 18 (Hi-Lo, multi-deck). Insurance is entry number one.
ILLUSTRIOUS_18: List[Deviation] = [
    Deviation("insurance", None, "A", 3.0, "INS", "Insurance at TC +3"),
    Deviation("hard", 16, "10", 0.0, "S", "16 v 10: stand at TC ≥ 0"),
    Deviation("hard", 15, "10", 4.0, "S", "15 v 10: stand at TC ≥ +4"),
    Deviation("pair", "10", "5", 5.0, "P", "10,10 v 5: split at TC ≥ +5"),
    Deviation("pair", "10", "6", 4.0, "P", "10,10 v 6: split at TC ≥ +4"),
    Deviation("hard", 10, "10", 4.0, "D", "10 v 10: double at TC ≥ +4"),
    Deviation("hard", 12, "3", 2.0, "S", "12 v 3: stand at TC ≥ +2"),
    Deviation("hard", 12, "2", 3.0, "S", "12 v 2: stand at TC ≥ +3"),
    Deviation("hard", 11, "A", 1.0, "D", "11 v A: double at TC ≥ +1"),
    Deviation("hard", 9, "2", 1.0, "D", "9 v 2: double at TC ≥ +1"),
    Deviation("hard", 10, "A", 4.0, "D", "10 v A: double at TC ≥ +4"),
    Deviation("hard", 9, "7", 3.0, "D", "9 v 7: double at TC ≥ +3"),
    Deviation("hard", 16, "9", 5.0, "S", "16 v 9: stand at TC ≥ +5"),
    Deviation("hard", 13, "2", -1.0, "S", "13 v 2: hit below TC −1"),
    Deviation("hard", 12, "4", 0.0, "S", "12 v 4: hit below TC 0"),
    Deviation("hard", 12, "5", -2.0, "S", "12 v 5: hit below TC −2"),
    Deviation("hard", 12, "6", -1.0, "S", "12 v 6: hit below TC −1"),
    Deviation("hard", 13, "3", -2.0, "S", "13 v 3: hit below TC −2"),
]

# Fab 4 late-surrender indices.
FAB_4: List[Deviation] = [
    Deviation("hard", 14, "10", 3.0, "R", "14 v 10: surrender at TC ≥ +3"),
    Deviation("hard", 15, "10", 0.0, "R", "15 v 10: surrender at TC ≥ 0"),
    Deviation("hard", 15, "9", 2.0, "R", "15 v 9: surrender at TC ≥ +2"),
    Deviation("hard", 15, "A", 1.0, "R", "15 v A: surrender at TC ≥ +1"),
]


@dataclass
class Advice:
    action: str = "—"
    code: str = ""
    basic_action: str = "—"
    deviation: Optional[str] = None
    insurance: bool = False
    total: int = 0
    soft: bool = False
    pair: Optional[str] = None
    note: str = ""


def hand_value(cards: Sequence[str]) -> Tuple[int, bool]:
    """Best total for a hand, plus whether an ace is still counted as 11."""
    total = sum(RANK_VALUE.get(c, 0) for c in cards)
    aces = sum(1 for c in cards if c == "A")
    soft = aces > 0
    while total > 21 and aces > 0:
        total -= 10
        aces -= 1
        soft = aces > 0
    return total, soft and total <= 21


def normalise_upcard(card: str) -> str:
    """Map J/Q/K onto the '10' column."""
    return "10" if card in ("J", "Q", "K") else card


def _cell(row: str, upcard: str) -> str:
    try:
        return row[UPCARDS.index(normalise_upcard(upcard))]
    except ValueError:
        return "H"


def _apply_h17(kind: str, key: object, upcard: str, code: str) -> str:
    up = normalise_upcard(upcard)
    for k, ky, u, new in H17_OVERRIDES:
        if k == kind and ky == key and u == up:
            return new
    return code


def basic_code(cards: Sequence[str], upcard: str, rules: Rules) -> Tuple[str, str, object]:
    """Return ``(code, kind, key)`` from the basic-strategy tables."""
    up = normalise_upcard(upcard)
    is_pair = (len(cards) == 2
               and normalise_upcard(cards[0]) == normalise_upcard(cards[1]))

    if is_pair:
        key = normalise_upcard(cards[0])
        row = PAIRS.get(key)
        if row:
            code = _cell(row, up)
            if rules.hits_soft_17:
                code = _apply_h17("pair", key, up, code)
            if code == "Y":
                code = "P" if rules.das else ""
            if code:
                return code, "pair", key

    total, soft = hand_value(cards)
    if soft and 13 <= total <= 21:
        code = _cell(SOFT[total], up)
        if rules.hits_soft_17:
            code = _apply_h17("soft", total, up, code)
        return code, "soft", total

    clamped = max(5, min(21, total))
    code = _cell(HARD[clamped], up)
    if rules.hits_soft_17:
        code = _apply_h17("hard", clamped, up, code)
    return code, "hard", clamped


def _resolve(code: str, cards: Sequence[str], rules: Rules) -> Tuple[str, str]:
    """Turn a table cell into a playable action given the rules and hand size."""
    can_double = len(cards) == 2
    if code == "D":
        return ("D", "Double") if can_double else ("H", "Hit")
    if code == "V":
        return ("D", "Double") if can_double else ("S", "Stand")
    if code == "R":
        if rules.surrender and can_double:
            return "R", "Surrender"
        # Late surrender unavailable: 15 and 16 fall back to hitting, 17 stands.
        total, _ = hand_value(cards)
        return ("S", "Stand") if total >= 17 else ("H", "Hit")
    return code, ACTION_NAMES.get(code, code)


def advise(cards: Sequence[str], upcard: str, true_count: float,
           rules: Optional[Rules] = None, use_deviations: bool = True) -> Advice:
    """Full recommendation for a hand at the current true count."""
    rules = rules or Rules()
    cards = [normalise_upcard(c) if c in ("J", "Q", "K") else c for c in cards]
    if not cards or not upcard:
        return Advice(note="Enter your cards and the dealer upcard.")

    total, soft = hand_value(cards)
    is_pair = (len(cards) == 2 and cards[0] == cards[1])
    up = normalise_upcard(upcard)

    code, kind, key = basic_code(cards, up, rules)
    basic_code_resolved, basic_name = _resolve(code, cards, rules)

    final_code, final_name = basic_code_resolved, basic_name
    deviation_label: Optional[str] = None

    if total > 21:
        return Advice(action="Bust", code="", basic_action="Bust",
                      total=total, soft=False, note="Hand is over 21.")

    if use_deviations:
        for dev in FAB_4 + ILLUSTRIOUS_18:
            if dev.kind == "insurance":
                continue
            if dev.upcard != up:
                continue
            if dev.kind == "pair":
                if not is_pair or cards[0] != dev.key:
                    continue
            elif dev.kind == "hard":
                if soft or is_pair or total != dev.key:
                    continue
            elif dev.kind == "soft":
                if not soft or total != dev.key:
                    continue

            if dev.action == "R" and not rules.surrender:
                continue

            at_or_above = true_count >= dev.index
            want = dev.action if at_or_above else None
            if want is None:
                # Below the index the play reverts to the *other* side of the
                # deviation, which for the negative indices means hitting.
                if dev.index < 0 and dev.action == "S":
                    want = "H"
                elif dev.index <= 0 and dev.action == "S" and true_count < dev.index:
                    want = "H"
            if want is None:
                continue

            resolved, name = _resolve(want, cards, rules)
            if resolved != basic_code_resolved:
                final_code, final_name = resolved, name
                deviation_label = dev.label
            break

    insurance = use_deviations and true_count >= 3.0 and up == "A"

    note = ""
    if not use_deviations:
        note = "Index plays are Hi-Lo specific — showing basic strategy only."
    elif total == 21 and len(cards) == 2:
        final_name, note = "Blackjack", "Nice."

    return Advice(
        action=final_name,
        code=final_code,
        basic_action=basic_name,
        deviation=deviation_label,
        insurance=insurance,
        total=total,
        soft=soft,
        pair=cards[0] if is_pair else None,
        note=note,
    )


def deviation_watchlist(true_count: float, limit: int = 6) -> List[Tuple[str, bool]]:
    """Index plays that are currently live, for the UI's 'in effect now' list."""
    out: List[Tuple[str, bool]] = []
    for dev in ILLUSTRIOUS_18 + FAB_4:
        active = true_count >= dev.index if dev.index >= 0 else true_count < dev.index
        if active:
            out.append((dev.label, True))
    return out[:limit]
