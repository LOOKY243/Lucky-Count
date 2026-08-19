"""Reading real cards through a camera.

A card on a screen is an axis-aligned rectangle of known colour. A card on a
table, seen from a player's eye line, is none of those things: it is a
quadrilateral in perspective, lit unevenly, possibly rotated to any angle, and
photographed by a sensor that adds noise and blur.

So this turns the camera problem back into the screen problem, per white blob,
in two ways at once:

* **As one card.** If the blob is a card-shaped quadrilateral, warp it flat
  into a canonical upright card and read the index. Exact, and it copes with a
  card at any angle whatsoever.
* **As a group of cards.** A dealt hand is fanned, so its cards touch and melt
  into a single blob that no longer has four corners -- or worse, still has
  four and reads as one enormous card. So the blob is also de-rotated upright,
  its exposure normalised, and handed to the screen pipeline, which already
  knows how to pull overlapping cards apart by their corner indices.

Whichever reading yields more cards wins. Isolated cards go down the exact
path; hands go down the group path; neither needs to be detected in advance.

Two further details matter for real cards specifically:

* Thresholding must adapt. A fixed brightness cut that works under one lamp
  fails under the next, so the white level is found per frame.
* A warped card may come out upside down. Real cards print the index twice,
  rotated 180 degrees, precisely so either way up is readable -- so a failed
  read is retried on the flipped card before giving up.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import cards as screen_cards
from .config import DetectConfig
from .cards import CardBox, _dedupe, _merge_horizontal
from .detection import _classify
from .templates import TemplateStore

# Canonical size a detected card is flattened to before reading.
CARD_W, CARD_H = 200, 300

# A playing card is 1.4 long side to short. Perspective stretches that, so the
# band is generous; the rank read is the real arbiter.
RATIO_MIN, RATIO_MAX = 1.15, 1.85

# Where the rank index sits on a flattened card, as fractions of it. Covers a
# corner index and a centred rank in one window.
INDEX_BOX = (0.02, 0.02, 0.42, 0.52)

# All measured, not guessed. One real card flattens to an index scoring 0.85+
# against 0.67 for a fanned hand flattened as one; real blobs fill 0.85-1.00 of
# their bounding rectangle against 0.45-0.70 for sensor noise; a real index runs
# 0.10 of the short side and up; and the worst true rank read was 0.82 against
# 0.70 for the best false one off a dark frame.
CONFIDENT_SINGLE = 0.80
MIN_BLOB_FILL = 0.75
MIN_INDEX_FRACTION = 0.05
MIN_RANK_SCORE = 0.75


@dataclass
class IrlScan:
    cards: List[CardBox] = field(default_factory=list)
    quads: List[np.ndarray] = field(default_factory=list)
    considered: int = 0
    elapsed_ms: float = 0.0
    mask: Optional[np.ndarray] = None

    @property
    def surfaces(self) -> int:
        """Named to match CardScan, so the engine reports either the same way."""
        return self.considered


def adaptive_white_mask(frame_bgr: np.ndarray, cfg: DetectConfig) -> np.ndarray:
    """White card faces, with the white level found from this frame.

    Room lighting moves the absolute brightness of a card by a long way, so a
    fixed cut is unusable. Otsu picks the split between the bright things and
    the table for whatever the exposure happens to be; the saturation test then
    keeps it to things that are actually white rather than merely bright.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    saturation, value = hsv[:, :, 1], hsv[:, :, 2]
    blurred = cv2.GaussianBlur(value, (5, 5), 0)
    level, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Never trust Otsu below the configured floor: a frame containing no card
    # at all would otherwise split the felt in half and call the lighter side white.
    level = max(float(level), float(cfg.min_card_brightness))
    white = (value >= level) & (saturation <= cfg.max_card_saturation + 25)
    mask = white.astype(np.uint8) * 255
    # Opened hard enough to erase thin white things -- the painted betting
    # circle, table lettering, the highlight along a chip rim -- because where
    # one of those touches a card it fuses with it and destroys its outline. A
    # card readable at all is far wider than this, and only loses its corners.
    return cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    ordered = np.zeros((4, 2), dtype=np.float32)
    total = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(total)]        # smallest x+y
    ordered[2] = pts[np.argmax(total)]        # largest x+y
    diff = np.diff(pts, axis=1).ravel()
    ordered[1] = pts[np.argmin(diff)]         # smallest y-x
    ordered[3] = pts[np.argmax(diff)]
    return ordered


def _side_lengths(quad: np.ndarray) -> Tuple[float, float]:
    tl, tr, br, bl = quad
    top = float(np.linalg.norm(tr - tl))
    right = float(np.linalg.norm(br - tr))
    bottom = float(np.linalg.norm(br - bl))
    left = float(np.linalg.norm(bl - tl))
    return (top + bottom) / 2.0, (left + right) / 2.0


def _blob_quad(contour: np.ndarray, cfg: DetectConfig) -> Optional[np.ndarray]:
    """This blob as a single card-shaped quadrilateral, if it is one."""
    area = float(cv2.contourArea(contour))
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
    if len(approx) != 4 or not cv2.isContourConvex(approx):
        return None
    quad = order_corners(approx)
    width, height = _side_lengths(quad)
    if width < 12 or height < 12:
        return None
    long_side, short_side = max(width, height), min(width, height)
    if not (RATIO_MIN <= long_side / short_side <= RATIO_MAX):
        return None
    # A perspective view still fills most of its own quad; a random
    # four-sided blob does not.
    if area < 0.7 * cv2.contourArea(quad.reshape(4, 1, 2).astype(np.int32)):
        return None
    return quad


def _card_blobs(mask: np.ndarray, cfg: DetectConfig) -> List[np.ndarray]:
    """White regions big enough, and solid enough, to be cards.

    Solidity is what separates a card from a camera's imagination. A card, or a
    hand of them, is a filled rectangle and packs its own bounding box tightly.
    Sensor noise in a dim room also clumps into large pale regions, but ragged
    ones -- measured 0.45 to 0.70 full against 0.85 and up for real cards. That
    gap is worth more here than any amount of later filtering, because it
    rejects the blob before anything inside it can be read as a rank.
    """
    contours, _hier = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
    kept: List[np.ndarray] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < cfg.min_card_area:
            continue
        (width, height) = cv2.minAreaRect(contour)[1]
        if width * height <= 0 or area / (width * height) < MIN_BLOB_FILL:
            continue
        kept.append(contour)
    return kept


def find_card_quads(frame_bgr: np.ndarray, cfg: DetectConfig
                    ) -> Tuple[List[np.ndarray], np.ndarray, int]:
    """Card-shaped quadrilaterals anywhere in the frame, at any angle."""
    mask = adaptive_white_mask(frame_bgr, cfg)
    blobs = _card_blobs(mask, cfg)
    quads = [q for q in (_blob_quad(b, cfg) for b in blobs) if q is not None]
    return quads, mask, len(blobs)


def warp_card(frame_bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Flatten one quadrilateral into an upright canonical card."""
    width, height = _side_lengths(quad)
    if width > height:
        # Card is lying on its side: rotate the corner order a quarter turn so
        # the flattened result comes out portrait.
        quad = np.roll(quad, -1, axis=0)
    target = np.array([[0, 0], [CARD_W - 1, 0],
                       [CARD_W - 1, CARD_H - 1], [0, CARD_H - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), target)
    return cv2.warpPerspective(frame_bgr, matrix, (CARD_W, CARD_H))


def _index_ink(card_bgr: np.ndarray, cfg: DetectConfig) -> Optional[np.ndarray]:
    """Binary ink of the rank index on a flattened card."""
    fx, fy, fw, fh = INDEX_BOX
    h, w = card_bgr.shape[:2]
    crop = card_bgr[int(fy * h):int((fy + fh) * h), int(fx * w):int((fx + fw) * w)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # Same rule as on screen: printing is the red or black on a white face.
    black = (saturation < 110) & (value < 175)
    red = ((hue <= 14) | (hue >= 166)) & (saturation >= 80)
    ink = ((black | red).astype(np.uint8)) * 255
    return cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))


def read_card(card_bgr: np.ndarray, store: TemplateStore, cfg: DetectConfig,
              cache: Optional[Dict] = None) -> Tuple[Optional[str], float]:
    """Read the rank off a flattened card, trying it both ways up."""
    best_rank, best_score = None, -1.0
    for flipped in (False, True):
        image = cv2.rotate(card_bgr, cv2.ROTATE_180) if flipped else card_bgr
        ink = _index_ink(image, cfg)
        if ink is None:
            continue
        num, _labels, stats, _cent = cv2.connectedComponentsWithStats(ink, 8)
        pieces = []
        ih, iw = ink.shape[:2]
        for i in range(1, num):
            x, y, w, h, area = (int(stats[i, k]) for k in range(5))
            if h < 8 or w < 3 or area < 20:
                continue
            if h > ih * 0.92 or w > iw * 0.92:
                continue
            pieces.append((x, y, w, h))
        if not pieces:
            continue
        tallest = max(p[3] for p in pieces)
        candidates = [p for p in pieces if p[3] >= tallest * 0.65]
        candidates = candidates + _merge_horizontal(candidates)
        for (x, y, w, h) in candidates:
            crop = ink[y:y + h, x:x + w]
            if crop.size == 0:
                continue
            rank, score = _classify(crop, store,
                                    max(cfg.rank_threshold, MIN_RANK_SCORE), cache)
            if rank is not None and score > best_score:
                best_rank, best_score = rank, score
    return best_rank, max(0.0, best_score)


def _normalise_exposure(patch_bgr: np.ndarray, target: float = 235.0) -> np.ndarray:
    """Gain the patch so its card white lands where the screen pipeline expects.

    The screen pipeline thresholds at fixed brightness because a monitor always
    renders white as white. A room does not, so the exposure is corrected here
    instead of loosening thresholds that are doing useful work.
    """
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    saturation, value = hsv[:, :, 1], hsv[:, :, 2]
    pale = value[saturation <= 90]
    if pale.size < 100:
        return patch_bgr
    # The bright end of the unsaturated pixels is the card face; not the very
    # top, which is specular glare off the plastic coating.
    level = float(np.percentile(pale, 92))
    if level < 1.0:
        return patch_bgr
    gain = float(np.clip(target / level, 0.7, 3.0))
    if 0.95 <= gain <= 1.05:
        return patch_bgr
    return cv2.convertScaleAbs(patch_bgr, alpha=gain, beta=0.0)


def _long_edge_angle(contour: np.ndarray) -> float:
    """Angle of the longest side of the blob's tightest rectangle, in degrees."""
    box = cv2.boxPoints(cv2.minAreaRect(contour))
    edges = [box[(i + 1) % 4] - box[i] for i in range(4)]
    longest = max(edges, key=lambda e: float(np.hypot(e[0], e[1])))
    return float(np.degrees(np.arctan2(longest[1], longest[0])))


def _rotate_upright(patch: np.ndarray, angle: float
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate a patch by ``angle``, keeping all of it, with the way back."""
    h, w = patch.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(h * sin + w * cos) + 1, int(h * cos + w * sin) + 1
    matrix[0, 2] += new_w / 2.0 - w / 2.0
    matrix[1, 2] += new_h / 2.0 - h / 2.0
    rotated = cv2.warpAffine(patch, matrix, (new_w, new_h),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return rotated, cv2.invertAffineTransform(matrix)


def _map_back(box: CardBox, inverse: np.ndarray,
              offset: Tuple[int, int]) -> np.ndarray:
    """Corners of a box found in a rotated patch, back in frame coordinates."""
    x, y, w, h = float(box.x), float(box.y), float(box.w), float(box.h)
    corners = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    mapped = cv2.transform(corners.reshape(-1, 1, 2), inverse).reshape(-1, 2)
    mapped[:, 0] += offset[0]
    mapped[:, 1] += offset[1]
    return mapped


def _dominant_row(found: List[CardBox]) -> List[CardBox]:
    """Keep the row of indices, discarding readings that sit off it.

    Cards in a hand are dealt in a line, so once the blob is upright their
    indices share a y band. A reading a whole card-height below that band is
    not another card: it is the upside-down second index of one already in it,
    which perspective can distort enough to slip past the pip test.
    """
    if len(found) < 2:
        return found
    typical = float(np.median([c.h for c in found]))
    band = max(1.5 * typical, 12.0)
    rows: List[List[CardBox]] = []
    for card in sorted(found, key=lambda c: c.y + c.h / 2.0):
        centre = card.y + card.h / 2.0
        if rows and centre - (rows[-1][-1].y + rows[-1][-1].h / 2.0) <= band:
            rows[-1].append(card)
        else:
            rows.append([card])
    # Most cards wins; a tie goes to the better-recognised row, which is the
    # one printed the right way up.
    return max(rows, key=lambda r: (len(r), sum(c.score for c in r)))


def read_group(frame_bgr: np.ndarray, contour: np.ndarray, store: TemplateStore,
               cfg: DetectConfig) -> List[Tuple[CardBox, np.ndarray]]:
    """Read a blob as a fanned hand: de-rotate it, then use the screen reader.

    Cards in a hand touch, so they arrive as one white region with no usable
    outline. What they do still have is the corner index each card prints
    precisely so it stays readable when overlapped -- which is exactly what the
    screen pipeline keys on.
    """
    x, y, w, h = cv2.boundingRect(contour)
    pad = 10
    frame_h, frame_w = frame_bgr.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(frame_w, x + w + pad), min(frame_h, y + h + pad)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return []
    patch = _normalise_exposure(frame_bgr[y0:y1, x0:x1])

    # All four right angles: the blob's long axis is the fan's, not the cards',
    # and upright is not upside down. A card the wrong way up has no pip under
    # its index and reads as nothing, so the cards found are the orientation test.
    theta = _long_edge_angle(contour)
    # Scale the smallest acceptable glyph to the region being read, so noise
    # inside a large blob cannot pass as an index on a large card.
    short_side = min(cv2.minAreaRect(contour)[1])
    tight = replace(cfg,
                    glyph_min_h=max(cfg.glyph_min_h,
                                    int(round(MIN_INDEX_FRACTION * short_side))),
                    rank_threshold=max(cfg.rank_threshold, MIN_RANK_SCORE),
                    # These are real cards, so the rank always sits above its
                    # suit and anything without a pip under it is not one.
                    require_suit_pip=True)
    best: List[Tuple[CardBox, np.ndarray]] = []
    for angle in (theta - 90.0, theta, theta + 90.0, theta + 180.0):
        rotated, inverse = _rotate_upright(patch, angle)
        found = _dominant_row(screen_cards.scan(rotated, store, tight).cards)
        if len(found) <= len(best):
            continue
        best = [(card, _map_back(card, inverse, (x0, y0))) for card in found]
    return best


def _as_box(quad: np.ndarray, rank: Optional[str], score: float) -> CardBox:
    xs, ys = quad[:, 0], quad[:, 1]
    return CardBox(x=int(xs.min()), y=int(ys.min()),
                   w=int(xs.max() - xs.min()), h=int(ys.max() - ys.min()),
                   rank=rank, score=score)


def scan(frame_bgr: np.ndarray, store: TemplateStore, cfg: DetectConfig,
         want_mask: bool = False) -> IrlScan:
    """Find and read every real card visible in a camera frame.

    Each white region is read twice -- once as a single card in perspective,
    once as a fanned hand -- and the richer reading is kept. An isolated card
    resolves through the first; a dealt hand, which would otherwise register as
    one giant card, resolves through the second.
    """
    t0 = cv2.getTickCount()
    mask = adaptive_white_mask(frame_bgr, cfg)
    blobs = _card_blobs(mask, cfg)
    cache: Dict = {}
    cards: List[CardBox] = []
    kept: List[np.ndarray] = []

    for contour in blobs:
        single: List[Tuple[CardBox, np.ndarray]] = []
        confident = False
        quad = _blob_quad(contour, cfg)
        if quad is not None:
            rank, score = read_card(warp_card(frame_bgr, quad), store, cfg, cache)
            if rank is not None:
                single = [(_as_box(quad, rank, score), quad)]
                confident = score >= CONFIDENT_SINGLE

        # One clean card is the common case and is already settled; only a
        # doubtful blob is worth re-reading four ways as a hand.
        group = [] if confident else read_group(frame_bgr, contour, store, cfg)
        chosen = group if len(group) > len(single) else single
        for card, outline in chosen:
            cards.append(card)
            kept.append(outline)

    elapsed = (cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000.0
    deduped = _dedupe(cards)
    keep = {id(c) for c in deduped}
    outlines = [q for c, q in zip(cards, kept) if id(c) in keep]
    return IrlScan(cards=deduped, quads=outlines, considered=len(blobs),
                   elapsed_ms=elapsed, mask=mask if want_mask else None)


def annotate(frame_bgr: np.ndarray, scan_result: IrlScan) -> np.ndarray:
    """Draw the detected quads and their ranks, for the preview."""
    out = frame_bgr.copy()
    for quad, card in zip(scan_result.quads, scan_result.cards):
        pts = quad.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, (60, 220, 90), 2)
        cv2.putText(out, card.rank or "?",
                    (int(quad[0][0]), max(16, int(quad[0][1]) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 220, 90), 2, cv2.LINE_AA)
    return out
