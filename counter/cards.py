"""Card-first recognition.

The earlier pipeline hunted for rank glyphs anywhere on screen and then tried to
decide which were cards. That is backwards, and it is why chip values and menu
text kept turning into cards.

This finds the **cards** first -- large, light, card-shaped rectangles -- and
only then looks inside each one for its rank. Interface text is never
card-shaped, so almost every false positive disappears by construction. It also
yields structure the old approach could not: which cards belong to which hand,
which is what the count needs for round detection and what the strategy display
needs to advise on a hand.

Layout assumptions are deliberately weak: a card is a light rectangle roughly
2:3, its rank is the topmost ink inside it, and hands are rows of cards. That
covers both centred-rank designs and traditional corner indices.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import DetectConfig
from .detection import _classify, _merge_horizontal
from .table_state import UNKNOWN, Hand, TableState
from .templates import TemplateStore

# A playing card is 2.5 x 3.5 inches, so 0.714 wide for its height. Perspective
# and rounded corners move that a little, so accept a band around it.
CARD_ASPECT = 0.714
ASPECT_MIN, ASPECT_MAX = 0.52, 0.95

# Fraction of a card's height searched for the rank. Covers a rank centred in
# the upper half as well as a corner index tucked at the very top.
RANK_BAND = 0.58


@dataclass
class CardBox:
    """One card found on the table."""

    x: int
    y: int
    w: int
    h: int
    rank: Optional[str] = None
    score: float = 0.0
    face_down: bool = False

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    @property
    def box(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


@dataclass
class CardScan:
    cards: List[CardBox] = field(default_factory=list)
    surfaces: int = 0          # light blobs considered
    elapsed_ms: float = 0.0
    mask: Optional[np.ndarray] = None


def _split_wide(x: int, y: int, w: int, h: int) -> List[Tuple[int, int, int, int]]:
    """Break a blob of touching cards into individual cards.

    Cards dealt tight against each other merge into one light region. The width
    tells us how many: a run of n cards is about n * 0.714 * height wide.
    """
    expected = CARD_ASPECT * h
    if expected <= 1:
        return [(x, y, w, h)]
    n = int(round(w / expected))
    if n <= 1:
        return [(x, y, w, h)]
    n = min(n, 12)
    step = w / float(n)
    return [(int(x + i * step), y, int(step), h) for i in range(n)]


def _dominant_size(boxes: Sequence[Tuple[int, int, int, int]],
                   tolerance: float = 0.32,
                   by_area: bool = True) -> List[Tuple[int, int, int, int]]:
    """Keep only boxes near the most common card height.

    Every card on a table is the same size, and interface furniture is not.
    Picking the height shared by the largest group separates the two without
    any per-site configuration -- no minimum pixel size to tune, and it follows
    the table automatically when the window is resized.
    """
    if len(boxes) < 2:
        return list(boxes)
    heights = np.array([b[3] for b in boxes], dtype=np.float32)
    weights = (np.array([b[2] * b[3] for b in boxes], dtype=np.float32)
               if by_area else np.ones(len(boxes), dtype=np.float32))
    # Score each candidate height by the total *area* that agrees with it, not
    # the count. Interface elements are small and can easily outnumber the
    # cards -- four little buttons beat three cards on a headcount -- but they
    # never outweigh them on area.
    best_score, best_h = -1.0, float(np.median(heights))
    for h in heights:
        agree = np.abs(heights - h) <= h * tolerance
        score = float(weights[agree].sum())
        if score > best_score:
            best_score, best_h = score, float(h)
    return [b for b in boxes if abs(b[3] - best_h) <= best_h * tolerance]


def white_mask(frame_bgr: np.ndarray, cfg: DetectConfig) -> np.ndarray:
    """Pixels that could be the face of a card.

    A playing card is *white*, not merely light. Testing brightness alone lets
    every pale interface element through -- a light green button is bright but
    heavily saturated. Requiring low saturation as well as high value is what
    separates a card face from coloured furniture.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    saturation, value = hsv[:, :, 1], hsv[:, :, 2]
    white = (value >= cfg.min_card_brightness) & (saturation <= cfg.max_card_saturation)
    return white.astype(np.uint8) * 255


def has_card_printing(frame_bgr: np.ndarray, box: Tuple[int, int, int, int],
                      cfg: DetectConfig) -> bool:
    """Does this rectangle look like a card: a white face with red or black print?

    Two independent conditions, and both matter:

    * the face is mostly **white**, which rejects coloured buttons, logos and
      card backs however card-shaped they are;
    * it carries a meaningful amount of **red or black** print, which rejects
      blank white panels such as dialogs and input fields.

    Deliberately *not* "all of its ink is red or black". Games draw things on
    top of cards -- a support bubble sat over one card here and accounted for
    more pixels than the card's own printing, which would fail a purity test
    while being obviously a card to any human.
    """
    x, y, w, h = box
    crop = frame_bgr[max(0, y):y + h, max(0, x):x + w]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Ink is whatever is not the white face. Testing for *darkness* instead
    # misses red completely: a saturated red pip has an HSV value of 255, so a
    # "value < threshold" test sees a blank card and throws away every heart
    # and diamond on the table.
    white = (value >= cfg.min_card_brightness) & (saturation <= cfg.max_card_saturation)
    total = float(crop.shape[0] * crop.shape[1])
    if total < 1 or float(white.mean()) < cfg.min_card_white_fraction:
        return False

    ink = ~white
    if not ink.any():
        return False
    black = ink & (saturation < 90)
    # OpenCV packs hue into 0..179, so red straddles both ends.
    red = ink & ((hue <= 12) | (hue >= 168)) & (value >= 60)
    printed = float((black | red).sum()) / total
    return printed >= cfg.min_card_print_fraction


def find_card_surfaces(frame_bgr: np.ndarray, cfg: DetectConfig
                       ) -> Tuple[List[Tuple[int, int, int, int]], np.ndarray]:
    """Locate white, card-shaped rectangles printed in red or black."""
    bright = white_mask(frame_bgr, cfg)
    # Shed speckle only. A morphological close big enough to swallow a printed
    # rank also bridges the gap between neighbouring cards, welding a hand into
    # one shapeless blob -- so holes are filled from contours instead, below.
    bright = cv2.morphologyEx(
        bright, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    contours, _hier = cv2.findContours(bright, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(bright)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)

    candidates: List[Tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 14 or h < 20:
            continue
        area = float(cv2.contourArea(contour))
        if area < cfg.min_card_area:
            continue
        # A card is a filled rectangle: its outline should account for most of
        # its bounding box. Rings, arcs and scattered text do not.
        if area < 0.72 * w * h:
            continue
        aspect = w / float(h)
        if aspect < ASPECT_MIN:
            continue
        if aspect <= ASPECT_MAX:
            candidates.append((x, y, w, h))
        else:
            candidates.extend(_split_wide(x, y, w, h))

    # A white rectangle is only a card if it is printed in red or black.
    candidates = [b for b in candidates if has_card_printing(frame_bgr, b, cfg)]

    # A size vote is a good filter on a full table and a bad one otherwise:
    # wide chrome gets cut into card-shaped pieces above, so five seat plates
    # become fifty fragments that outvote the cards. Measured early in a round,
    # one card per seat: 41 surfaces, every one chrome. Where the pip test
    # applies it rejects lettering on stronger evidence, so defer to it.
    if cfg.require_suit_pip:
        return candidates, filled
    return _dominant_size(candidates), filled


def _rank_ink(frame_bgr: np.ndarray, box: Tuple[int, int, int, int],
              cfg: DetectConfig) -> Optional[np.ndarray]:
    """Binary ink mask of the rank band inside one card."""
    x, y, w, h = box
    band_h = max(8, int(h * RANK_BAND))
    # Inset a little so the card's own border is not read as ink.
    inset = max(2, int(min(w, h) * 0.06))
    x0, y0 = x + inset, y + inset
    x1, y1 = x + w - inset, y + band_h
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    crop = frame_bgr[max(0, y0):y1, max(0, x0):x1]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    block = max(3, cfg.ink_block_size | 1)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, block, cfg.ink_offset)
    return ink


def _glyph_boxes_in(ink: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Ink components inside a card's rank band, largest-first."""
    num, _labels, stats, _cent = cv2.connectedComponentsWithStats(ink, 8)
    h, w = ink.shape[:2]
    boxes = []
    for i in range(1, num):
        bx, by, bw, bh, area = (int(stats[i, k]) for k in range(5))
        if bh < 5 or bw < 2:
            continue
        if area < 12:
            continue
        # Ignore anything hugging the border: that is the card edge, not ink.
        if bx <= 0 or by <= 0 or bx + bw >= w or by + bh >= h:
            continue
        if bh > h * 0.95 or bw > w * 0.95:
            continue
        boxes.append((bx, by, bw, bh))
    return boxes


def read_rank(frame_bgr: np.ndarray, box: Tuple[int, int, int, int],
              store: TemplateStore, cfg: DetectConfig,
              cache: Optional[Dict] = None) -> Tuple[Optional[str], float]:
    """Identify the rank printed on one card."""
    ink = _rank_ink(frame_bgr, box, cfg)
    if ink is None:
        return None, 0.0
    pieces = _glyph_boxes_in(ink)
    if not pieces:
        return None, 0.0

    # The rank is the tallest ink in the band; a '10' is two pieces side by
    # side, so offer the merged reading as well and let scoring choose.
    tallest = max(p[3] for p in pieces)
    candidates = [p for p in pieces if p[3] >= tallest * 0.7]
    candidates = candidates + _merge_horizontal(candidates)

    best_rank, best_score = None, -1.0
    for (bx, by, bw, bh) in candidates:
        crop = ink[by:by + bh, bx:bx + bw]
        if crop.size == 0:
            continue
        rank, score = _classify(crop, store, cfg.rank_threshold, cache)
        if rank is not None and score > best_score:
            best_rank, best_score = rank, score
    return best_rank, max(0.0, best_score)


def card_ink(frame_bgr: np.ndarray, cfg: DetectConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Red-or-black printing that sits on a white card face.

    Returns ``(ink, surfaces)``. This is the whole of the user's rule expressed
    as two masks: white faces, and the red or black marks printed on them.
    Everything else on screen -- coloured chips, felt text, buttons, badges --
    fails one half or the other.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    white = ((value >= cfg.min_card_brightness)
             & (saturation <= cfg.max_card_saturation)).astype(np.uint8) * 255
    white = cv2.morphologyEx(
        white, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    # Fill each white region from its outline, so a card becomes solid without
    # the printing punching holes in it -- and without a dilation that would
    # drag the surrounding dark pixels inside. That distinction matters: grown
    # regions turn light-on-dark interface text into "black print on white",
    # and the gaps between letters start reading as ranks.
    contours, _hier = cv2.findContours(white, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
    regions: List[Tuple[int, int, int, int]] = []
    filled = np.zeros_like(white)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = float(cv2.contourArea(contour))
        if area < cfg.min_card_area * 0.3 or w < 10 or h < 20:
            continue
        # A card face is a solid patch, not a scattering of strokes.
        if area < 0.6 * w * h:
            continue
        if not has_card_printing(frame_bgr, (x, y, w, h), cfg):
            continue
        regions.append((x, y, w, h))
        cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)

    # Cards in a hand share one height and interface panels do not -- usually.
    # With a card or two on the table the studio's plates outweigh them and the
    # cards are what gets masked out, which is the first pass of every deal. So
    # where the pip test applies, defer to it: it judges the mark's structure
    # rather than comparing sizes with whatever else is on screen.
    tall = [] if cfg.require_suit_pip else _dominant_size(regions, tolerance=0.30)
    if tall and len(tall) != len(regions):
        keep_mask = np.zeros_like(white)
        for (x, y, w, h) in tall:
            keep_mask[y:y + h, x:x + w] = 255
        filled = cv2.bitwise_and(filled, keep_mask)

    black = (saturation < 90) & (value < cfg.ink_max_value)
    red = ((hue <= 12) | (hue >= 168)) & (saturation >= 90) & (value >= 60)
    ink = ((black | red) & (filled > 0)).astype(np.uint8) * 255
    return ink, filled


def _suppress_suits(boxes: Sequence[Tuple[int, int, int, int]],
                    context: Optional[Sequence[Tuple[int, int, int, int]]] = None
                    ) -> List[Tuple[int, int, int, int]]:
    """Drop any glyph that sits directly under another one of similar size.

    Every card prints its rank above its suit, in both corner-index and centred
    designs. So a glyph with a similar-sized glyph immediately above it, in the
    same column, is a suit -- no template needed.

    The same rule settles a harder problem. A card prints its index twice,
    the second rotated 180 degrees in the opposite corner, so an unobscured
    card offers two readings of itself. Left alone that counts the card twice,
    and because 6 and 9 are each other upside down, the second reading is not
    even the same rank. But a rotated index puts its pip *above* its rank, so
    it fails this test exactly as a pip does, and only the upright index of
    each card survives.

    ``context`` is the full glyph field to judge against, which must include
    the pips: they are what does the suppressing, and they never survive
    classification to be in ``boxes`` themselves.
    """
    kept = []
    for box in boxes:
        x, y, w, h = box
        covered = False
        for (ox, oy, ow, oh) in (context if context is not None else boxes):
            if (ox, oy, ow, oh) == box:
                continue
            gap = y - (oy + oh)
            if not (-oh * 0.3 <= gap <= oh * 1.7):
                continue                      # not directly above
            if min(oh, h) / max(oh, h) < 0.45:
                continue                      # wildly different size
            overlap = min(x + w, ox + ow) - max(x, ox)
            if overlap > 0.45 * min(w, ow):
                covered = True
                break
        if not covered:
            kept.append(box)
    return kept


# Height a rank index is re-cut to before matching, when it arrives smaller. A
# live-dealer table is a video stream, so a 15-pixel index carries a couple of
# pixels of codec ringing on every stroke, a seventh of the glyph. Measured on
# stream-quality frames: 73% of cards read correctly at native size, 93% re-cut.
REFINE_TO_H = 34


def _refine_glyph(frame_bgr: np.ndarray, box: Tuple[int, int, int, int],
                  cfg: DetectConfig) -> Optional[np.ndarray]:
    """Re-cut one glyph straight from the frame, enlarged, on its own.

    The global ink mask is thresholded once for the whole table, which is right
    for finding things and wrong for reading them: a small glyph loses its
    thin strokes to a threshold set for the frame as a whole. This goes back to
    the pixels, enlarges just this glyph, and thresholds it against its own
    card face -- which is white, so the split is unambiguous.
    """
    x, y, w, h = box
    if h <= 0 or w <= 0 or h >= REFINE_TO_H:
        return None
    scale = min(4.0, REFINE_TO_H / float(h))
    pad = max(1, int(round(2.0 / scale)))
    fh, fw = frame_bgr.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(fw, x + w + pad), min(fh, y + h + pad)
    crop = frame_bgr[y0:y1, x0:x1]
    if crop.size == 0 or crop.shape[0] < 3 or crop.shape[1] < 2:
        return None
    big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    _level, ink = cv2.threshold(gray, 0, 255,
                                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # The pad can catch a neighbour -- the pip below, or the next card's index.
    # Keep only the mark this box was drawn around, which is the one covering
    # the middle.
    num, labels, stats, _cent = cv2.connectedComponentsWithStats(ink, 8)
    if num <= 1:
        return None
    cy, cx = ink.shape[0] // 2, ink.shape[1] // 2
    best, best_overlap = 0, 0
    half_y, half_x = max(1, ink.shape[0] // 4), max(1, ink.shape[1] // 4)
    middle = labels[max(0, cy - half_y):cy + half_y,
                    max(0, cx - half_x):cx + half_x]
    for i in range(1, num):
        overlap = int((middle == i).sum())
        if overlap > best_overlap:
            best, best_overlap = i, overlap
    if best == 0:
        return None
    bx, by, bw, bh = (int(stats[best, k]) for k in range(4))
    if bw < 2 or bh < 4:
        return None
    return (labels[by:by + bh, bx:bx + bw] == best).astype(np.uint8) * 255


def _has_pip_below(box: Tuple[int, int, int, int],
                   context: Sequence[Tuple[int, int, int, int]]) -> bool:
    """Does a suit pip sit under this glyph, as it does under every rank?

    This is the strongest thing that separates a card from an interface. Every
    playing card ever printed puts its rank directly above its suit, so a rank
    index is a *vertical* pair of marks. Interface text is horizontal: "SEAT 1",
    "PERFECT PAIRS", a dealer's name, a bet amount. None of their letters has
    anything beneath it, so none of them can pass -- however card-like the pale
    panel behind them looks, and whatever the letters score against a template.
    """
    x, y, w, h = box
    for (ox, oy, ow, oh) in context:
        if (ox, oy, ow, oh) == box:
            continue
        gap = oy - (y + h)
        if not (-h * 0.35 <= gap <= h * 1.30):
            continue                          # not directly below
        if min(oh, h) / max(oh, h) < 0.35:
            continue                          # too different in size to pair
        overlap = min(x + w, ox + ow) - max(x, ox)
        if overlap > 0.40 * min(w, ow):
            return True
    return False


def _inside(inner: Tuple[int, int, int, int],
            outer: Tuple[int, int, int, int]) -> bool:
    """Is ``inner`` a strictly smaller piece sitting within ``outer``?"""
    if inner == outer:
        return False
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    if iw * ih >= ow * oh:
        return False
    return (ix >= ox - 1 and iy >= oy - 1
            and ix + iw <= ox + ow + 1 and iy + ih <= oy + oh + 1)


def scan(frame_bgr: np.ndarray, store: TemplateStore, cfg: DetectConfig,
         want_mask: bool = False) -> CardScan:
    """Find every visible card on the table and read its rank.

    Works off the rank indices rather than whole card rectangles. A fanned hand
    shows only a sliver of each card beneath the top one -- far too little to
    recognise as a rectangle -- but the index is always left visible, because
    that is the entire point of fanning them that way.
    """
    t0 = cv2.getTickCount()
    ink, surfaces = card_ink(frame_bgr, cfg)

    num, _labels, stats, _cent = cv2.connectedComponentsWithStats(ink, 8)
    glyphs: List[Tuple[int, int, int, int]] = []
    for i in range(1, num):
        x, y, w, h, area = (int(stats[i, k]) for k in range(5))
        if h < cfg.glyph_min_h or h > cfg.glyph_max_h:
            continue
        if w < 2 or w > h * 2.6 or area < 12:
            continue
        glyphs.append((x, y, w, h))
    # A ten prints as two glyphs, so side-by-side pieces are also offered as one
    # candidate. Both readings compete; scoring decides.
    tokens = _merge_horizontal(glyphs, cfg.glyph_max_h)
    glyphs = glyphs + tokens

    # Classify before filtering by size. Sizing first goes wrong on corner-index
    # designs, where the big centre pip outweighs the little index and votes the
    # real ranks out; letting the templates reject pips first avoids that.
    cache: Dict = {}
    found: List[CardBox] = []
    for (x, y, w, h) in glyphs:
        crop = ink[y:y + h, x:x + w]
        if crop.size == 0:
            continue
        rank, score = _classify(crop, store, cfg.rank_threshold, cache)
        # A small glyph gets a second reading from the frame itself, enlarged.
        # Whichever reading is more confident is the one believed; the coarse
        # one is kept as a fallback so a failed re-cut can never lose a card.
        refined = _refine_glyph(frame_bgr, (x, y, w, h), cfg)
        if refined is not None:
            alt_rank, alt_score = _classify(refined, store, cfg.rank_threshold,
                                            cache)
            if alt_rank is not None and alt_score > score:
                rank, score = alt_rank, alt_score
        if rank is None:
            continue
        found.append(CardBox(x=x, y=y, w=w, h=h, rank=rank, score=score))

    # Every index on a table is the same size, so anything else that slipped
    # through classification is a different size and drops out here. Counted,
    # not weighted by area: indices are small and numerous, stray art is not.
    sized = _dominant_size([c.box for c in found], tolerance=0.30, by_area=False)
    keep = set(sized)
    found = [c for c in found if c.box in keep]

    # A glyph sitting directly under another of the same size is either a suit
    # pip beneath its rank, or the rank of an upside-down second index -- and
    # neither is a card to count. Judged against every glyph, not just the ones
    # that classified, since the pips doing the suppressing never classify.
    surviving = set(_suppress_suits([c.box for c in found], context=glyphs))
    found = [c for c in found if c.box in surviving]

    # A ten is the only two-glyph rank, and each half reads as something else
    # alone: '1' as a J, '0' as a Q, 9 or 6. So a merged token's halves belong
    # to it, whether it won its reading or was rejected as an upside-down index.
    settled = set(tokens) & {c.box for c in found}
    settled |= {t for t in tokens
                if t not in set(_suppress_suits(tokens, context=glyphs))}
    if settled:
        found = [c for c in found
                 if not any(_inside(c.box, t) for t in settled)]

    # Finally: a rank has its suit printed under it. Anything that reads as a
    # rank but has nothing beneath it is lettering -- a seat plate, a side-bet
    # badge, the dealer's name -- sitting on a pale panel that looks like a
    # card to everything upstream of here.
    if cfg.require_suit_pip:
        found = [c for c in found if _has_pip_below(c.box, glyphs)]

    cards = _dedupe(found)
    elapsed = (cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000.0
    return CardScan(cards=cards, surfaces=int(num - 1), elapsed_ms=elapsed,
                    mask=ink if want_mask else None)


# A rank index stands about this tall relative to the whole card, whatever the
# design: corner index or centred, the proportion barely moves. Below the target
# height the rank and its suit pip merge into one blob, and the pip test that
# keeps interface text out of the count has no pip to find.
INDEX_H_FRACTION = 0.145
TARGET_INDEX_H = 28.0


def reading_zoom(frame_bgr: np.ndarray, cfg: DetectConfig,
                 cap: float = 3.0) -> float:
    """How much to enlarge this frame before reading it.

    A live-dealer stream shows a card maybe a tenth the height of the frame, so
    its index lands on 11 to 16 pixels -- small enough that codec ringing is a
    seventh of every stroke, and small enough that the suit pip beneath the
    rank is not separately resolved. Enlarging first fixes both. Measured
    across studio layouts: 91.5% of cards read at native size with 7 spurious,
    95.8% enlarged with none.

    The factor comes from the cards actually on the table, so it suits whatever
    stream and window size the table is being played at.
    """
    surfaces, _mask = find_card_surfaces(frame_bgr, cfg)
    if not surfaces:
        return 1.0
    card_h = float(np.median([h for (_x, _y, _w, h) in surfaces]))
    index_h = card_h * INDEX_H_FRACTION
    if index_h <= 0.5:
        return 1.0
    return float(np.clip(TARGET_INDEX_H / index_h, 1.0, cap))


def scan_zoomed(frame_bgr: np.ndarray, store: TemplateStore, cfg: DetectConfig,
                zoom: float) -> CardScan:
    """Read the table enlarged, reporting positions in the original frame."""
    if zoom <= 1.02:
        return scan(frame_bgr, store, cfg)
    bigger = cv2.resize(frame_bgr, None, fx=zoom, fy=zoom,
                        interpolation=cv2.INTER_CUBIC)
    scaled = replace(cfg,
                     min_card_area=int(cfg.min_card_area * zoom * zoom),
                     glyph_max_h=int(round(cfg.glyph_max_h * zoom)),
                     glyph_min_h=max(cfg.glyph_min_h,
                                     int(round(cfg.glyph_min_h * zoom * 0.5))))
    result = scan(bigger, store, scaled)
    back = [CardBox(x=int(c.x / zoom), y=int(c.y / zoom),
                    w=max(1, int(c.w / zoom)), h=max(1, int(c.h / zoom)),
                    rank=c.rank, score=c.score, face_down=c.face_down)
            for c in result.cards]
    return CardScan(cards=back, surfaces=result.surfaces,
                    elapsed_ms=result.elapsed_ms, mask=result.mask)


def _dedupe(cards: Sequence[CardBox]) -> List[CardBox]:
    """One reading per index: keep the strongest of any overlapping pair."""
    kept: List[CardBox] = []
    for card in sorted(cards, key=lambda c: -c.score):
        clash = False
        for other in kept:
            ix = max(0, min(card.x + card.w, other.x + other.w) - max(card.x, other.x))
            iy = max(0, min(card.y + card.h, other.y + other.h) - max(card.y, other.y))
            inter = ix * iy
            if inter and inter / float(min(card.w * card.h, other.w * other.h)) > 0.4:
                clash = True
                break
        if not clash:
            kept.append(card)
    return sorted(kept, key=lambda c: (c.y, c.x))


# ---------------------------------------------------------------- grouping


def group_into_hands(cards: Sequence[CardBox]) -> TableState:
    """Cluster cards into hands by row, then by horizontal adjacency.

    Blackjack lays a hand out as a row of touching or near-touching cards, and
    the dealer's row sits above the players'. That is enough structure to
    recover who holds what without knowing anything about a specific site.
    """
    live = [c for c in cards if c.rank is not None or c.face_down]
    if not live:
        return TableState(hands=[])

    # Positions are rank indices, so the scale that matters is the index size,
    # not the card's. Cards in a fanned hand sit only a little wider apart than
    # their own indices; separate hands sit far apart.
    heights = [c.h for c in live]
    typical = float(np.median(heights))
    row_tolerance = max(12.0, typical * 1.2)

    # -- rows, by vertical position
    rows: List[List[CardBox]] = []
    for card in sorted(live, key=lambda c: c.cy):
        placed = False
        for row in rows:
            if abs(np.median([c.cy for c in row]) - card.cy) <= row_tolerance:
                row.append(card)
                placed = True
                break
        if not placed:
            rows.append([card])

    # -- within a row, split into hands where the spacing jumps
    hands: List[List[CardBox]] = []
    row_of_hand: List[int] = []
    for index, row in enumerate(sorted(rows, key=lambda r: np.median([c.cy for c in r]))):
        row = sorted(row, key=lambda c: c.x)
        gaps = [b.x - (a.x + a.w) for a, b in zip(row, row[1:])]
        # Cards within a hand are evenly spaced, whatever that spacing is --
        # a tight fan or a wide row. A separate hand shows up as a gap several
        # times the usual one, so the threshold is derived from the row itself
        # rather than guessed from the glyph size.
        usual = float(np.median(gaps)) if gaps else 0.0
        gap_limit = max(2.2 * max(usual, 1.0), 2.0 * typical)
        current = [row[0]]
        for previous, card in zip(row, row[1:]):
            if card.x - (previous.x + previous.w) > gap_limit:
                hands.append(current)
                row_of_hand.append(index)
                current = [card]
            else:
                current.append(card)
        hands.append(current)
        row_of_hand.append(index)

    # The topmost row is the dealer's.
    out: List[Hand] = []
    seat = 0
    for hand, row_index in zip(hands, row_of_hand):
        ranks = [c.rank if c.rank else UNKNOWN for c in sorted(hand, key=lambda c: c.x)]
        if row_index == 0 and len(rows) > 1:
            out.append(Hand(key="dealer", cards=ranks))
        else:
            seat += 1
            out.append(Hand(key=f"player-{seat}", cards=ranks))
    return TableState(hands=out)


def annotate(frame_bgr: np.ndarray, cards: Sequence[CardBox],
             state: Optional[TableState] = None) -> np.ndarray:
    """Draw what was found, for the debug view and diagnostics."""
    out = frame_bgr.copy()
    for card in cards:
        colour = (60, 220, 90) if card.rank else (80, 160, 250)
        cv2.rectangle(out, (card.x, card.y),
                      (card.x + card.w, card.y + card.h), colour, 2)
        label = card.rank if card.rank else "?"
        cv2.putText(out, label, (card.x + 4, max(14, card.y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
    if state is not None:
        for i, hand in enumerate(state.hands):
            cv2.putText(out, f"{hand.key}: {' '.join(hand.cards)}",
                        (12, 26 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (240, 240, 240), 2, cv2.LINE_AA)
    return out
