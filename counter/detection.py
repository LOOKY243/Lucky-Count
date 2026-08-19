"""Card rank recognition from a screen frame.

Why rank *indices* rather than whole cards: in blackjack the cards in a hand
overlap heavily, so the only part reliably visible on every card is the rank
glyph in the top-left corner. We therefore never try to segment a whole card --
we find dark glyphs sitting on light (card-coloured) pixels and classify them.

Two methods share one output type:

``components``
    Extract connected ink components, merge horizontally adjacent pieces (so
    '1'+'0' becomes '10'), then classify each candidate by resizing every
    template to the candidate's box. Fast and scale-invariant, so no
    calibration is needed. This is the default.

``sweep``
    Classic multi-scale ``cv2.matchTemplate`` over the whole ink mask. Slower,
    but it copes with glyphs that break into pieces or touch the card border.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import DetectConfig
from .counting import RANKS
from .templates import TEMPLATE_PAD, TemplateStore, scaled_variants

# Glyph size bounds in pixels; anything outside is table furniture, not a rank.
# The floor is deliberately low: a browser blackjack table at windowed size can
# render its rank index in as little as 7px of ink.
MIN_GLYPH_H = 6
MAX_GLYPH_H = 70


@dataclass
class Detection:
    rank: str
    score: float
    x: int
    y: int
    w: int
    h: int
    is_red: Optional[bool] = None
    method: str = "components"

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
class FrameResult:
    detections: List[Detection]
    ink: Optional[np.ndarray] = None
    card_mask: Optional[np.ndarray] = None
    candidates: int = 0
    elapsed_ms: float = 0.0


def preprocess(frame_bgr: np.ndarray, cfg: DetectConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(ink_mask, card_mask)`` as 0/255 uint8 images.

    ``card_mask`` is the light card surface with its glyph holes closed. Light
    blobs too small to be a card are dropped, which is what keeps the digits in
    chip values, bet boxes and other bright UI furniture out of the count.
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    block = max(3, cfg.ink_block_size | 1)  # adaptiveThreshold demands an odd window
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
        block, cfg.ink_offset,
    )

    bright = (gray >= cfg.min_card_brightness).astype(np.uint8) * 255
    # Close over a glyph-sized window so the dark index becomes part of the card.
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    card_mask = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, close_k)
    card_mask = _drop_small_blobs(card_mask, cfg.min_card_area)
    # Pull in from the edges so the card outline does not register as a glyph.
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    card_inner = cv2.erode(card_mask, erode_k, iterations=1)

    if cfg.restrict_to_card_mask:
        ink = cv2.bitwise_and(ink, card_inner)

    # No morphological opening here on purpose: a 2x2 open erases the 1-2px
    # strokes of a small rank index. Speckle is removed instead by the area and
    # height filters in _component_boxes, which cannot damage a real glyph.
    return ink, card_mask


def _drop_small_blobs(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Keep only light regions big enough to plausibly be a playing card."""
    if min_area <= 0:
        return mask
    num, labels, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
    if num <= 1:
        return mask
    keep = np.zeros(num, dtype=bool)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        # A card is never a hairline: demand a sensible footprint too.
        if stats[i, cv2.CC_STAT_WIDTH] < 12 or stats[i, cv2.CC_STAT_HEIGHT] < 18:
            continue
        keep[i] = True
    return np.where(keep[labels], np.uint8(255), np.uint8(0))


# ---------------------------------------------------------------- candidates


def _component_boxes(ink: np.ndarray, min_h: int = MIN_GLYPH_H,
                     max_h: int = MAX_GLYPH_H) -> List[Tuple[int, int, int, int]]:
    num, _labels, stats, _cent = cv2.connectedComponentsWithStats(ink, 8)
    boxes: List[Tuple[int, int, int, int]] = []
    for i in range(1, num):
        x, y, w, h, area = (int(stats[i, k]) for k in range(5))
        if h < min_h or h > max_h:
            continue
        if w < 2 or w > h * 2.6:
            continue
        if area < 10 or area > w * h * 0.95:
            continue
        boxes.append((x, y, w, h))
    return boxes


def _merge_horizontal(boxes: Sequence[Tuple[int, int, int, int]],
                      max_h: int = MAX_GLYPH_H
                      ) -> List[Tuple[int, int, int, int]]:
    """Glue side-by-side pieces (the '1' and '0' of a ten) into one candidate.

    Returns merged boxes only; callers keep the originals too and let scoring
    decide which reading wins.
    """
    merged: List[Tuple[int, int, int, int]] = []
    ordered = sorted(boxes, key=lambda b: (b[0], b[1]))
    for i, a in enumerate(ordered):
        ax, ay, aw, ah = a
        for b in ordered[i + 1:]:
            bx, by, bw, bh = b
            gap = bx - (ax + aw)
            if gap > 0.5 * max(ah, bh):
                break  # ordered by x, nothing further left can be closer
            if gap < -0.3 * aw:
                continue
            # Similar height and strongly overlapping vertically?
            ratio = min(ah, bh) / max(ah, bh)
            if ratio < 0.55:
                continue
            overlap = min(ay + ah, by + bh) - max(ay, by)
            if overlap < 0.6 * min(ah, bh):
                continue
            nx, ny = min(ax, bx), min(ay, by)
            nw = max(ax + aw, bx + bw) - nx
            nh = max(ay + ah, by + bh) - ny
            if nh <= max_h and nw <= nh * 2.6:
                merged.append((nx, ny, nw, nh))
    return merged


# ---------------------------------------------------------------- matching


# Aspect window a candidate must fall in relative to a template: the cheap,
# decisive reject that stops a lone '0' from scoring as a '10'.
ASPECT_LO, ASPECT_HI = 0.62, 1.60

# Both images are resized up to a shared canvas before correlating; shrinking a
# candidate down to a small template throws away the detail separating a 9 from
# an 8. Measured, this widens the true/false gap from 0.10 to 0.13.
_MIN_COMPARE_H, _MIN_COMPARE_W = 28, 20
_COMPARE_BLUR = 3


def _prep_for_compare(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    resized = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
    if _COMPARE_BLUR > 1:
        resized = cv2.GaussianBlur(resized, (_COMPARE_BLUR, _COMPARE_BLUR), 0)
    out = resized.astype(np.float32)
    return out - out.mean()


# A match this strong will not be beaten, so scoring stops there. With a large
# template bank that skips most of the work.
_CERTAIN = 0.97


class _Candidate:
    """One candidate glyph, prepared once and reused across every template.

    Templates were already cached, but the *candidate* was being re-padded and
    re-scaled for each one -- dozens of identical resizes per glyph, since most
    templates resolve to the same comparison canvas. Hoisting that out is worth
    roughly half the detection time on a large bank.
    """

    __slots__ = ("padded", "h", "w", "_by_size")

    def __init__(self, mask: np.ndarray) -> None:
        if TEMPLATE_PAD:
            # Stored templates carry a one-pixel empty border, so the candidate
            # needs the same one. Without it the two glyphs sit at different
            # offsets once stretched onto the shared canvas and the score
            # collapses -- invisibly at large sizes, ruinously at small ones
            # (a 15px index scored 0.35 instead of 0.89).
            mask = cv2.copyMakeBorder(
                mask, TEMPLATE_PAD, TEMPLATE_PAD, TEMPLATE_PAD, TEMPLATE_PAD,
                cv2.BORDER_CONSTANT, value=0)
        self.padded = mask
        self.h, self.w = mask.shape[:2]
        self._by_size: Dict[Tuple[int, int], Tuple[np.ndarray, float]] = {}

    def prepped(self, size: Tuple[int, int]) -> Tuple[np.ndarray, float]:
        got = self._by_size.get(size)
        if got is None:
            a = _prep_for_compare(self.padded, size)
            got = (a, float((a * a).sum()))
            self._by_size[size] = got
        return got


def _score(cand: _Candidate, template: np.ndarray,
           tpl_cache: Optional[Dict] = None) -> float:
    ch, cw = cand.h, cand.w
    th, tw = template.shape[:2]
    if ch < 4 or cw < 2 or th < 4 or tw < 2:
        return -1.0
    ca, ta = cw / float(ch), tw / float(th)
    if ta <= 0 or not (ASPECT_LO <= ca / ta <= ASPECT_HI):
        return -1.0

    size = (max(cw, tw, _MIN_COMPARE_W), max(ch, th, _MIN_COMPARE_H))
    a, a_energy = cand.prepped(size)
    if tpl_cache is not None:
        key = (id(template), size)
        got = tpl_cache.get(key)
        if got is None:
            b = _prep_for_compare(template, size)
            got = (b, float((b * b).sum()))
            tpl_cache[key] = got
        b, b_energy = got
    else:
        b = _prep_for_compare(template, size)
        b_energy = float((b * b).sum())

    denom = float(np.sqrt(a_energy * b_energy))
    if denom < 1e-6:
        return -1.0
    return float((a * b).sum() / denom)


def glyph_score(candidate: np.ndarray, template: np.ndarray,
                cache: Optional[Dict] = None) -> float:
    """Normalised correlation between a candidate glyph and a template."""
    if candidate.shape[0] < 3 or candidate.shape[1] < 2:
        return -1.0
    return _score(_Candidate(candidate), template, cache)


def _classify(candidate: np.ndarray, store: TemplateStore, threshold: float,
              cache: Optional[Dict] = None) -> Tuple[Optional[str], float]:
    if candidate.shape[0] < 3 or candidate.shape[1] < 2:
        return None, -1.0
    cand = _Candidate(candidate)
    best_rank: Optional[str] = None
    best_score = -1.0
    for rank in RANKS:
        for tpl in store.templates[rank]:
            s = _score(cand, tpl.mask, cache)
            if s > best_score:
                best_score, best_rank = s, rank
                if s >= _CERTAIN:
                    break
        if best_score >= _CERTAIN:
            break
    if best_rank is None or best_score < threshold:
        return None, best_score

    # Negative classes get the final say. The suit pip under a rank scores
    # around 0.82 against '4', which no threshold can separate from a genuine
    # small-glyph match -- but it looks far more like a suit than like a four.
    for tpl in store.iter_rejects():
        if _score(cand, tpl.mask, cache) >= best_score:
            return None, best_score
    return best_rank, best_score


def _nms(dets: List[Detection], overlap: float) -> List[Detection]:
    """Greedy non-max suppression across every rank at once."""
    if not dets:
        return []
    kept: List[Detection] = []
    for d in sorted(dets, key=lambda x: x.score, reverse=True):
        clash = False
        for k in kept:
            ix = max(0, min(d.x + d.w, k.x + k.w) - max(d.x, k.x))
            iy = max(0, min(d.y + d.h, k.y + k.h) - max(d.y, k.y))
            inter = ix * iy
            if inter <= 0:
                continue
            union = d.w * d.h + k.w * k.h - inter
            if union > 0 and inter / union > overlap:
                clash = True
                break
            # Also suppress a box almost entirely inside a stronger one.
            if inter / float(min(d.w * d.h, k.w * k.h)) > 0.75:
                clash = True
                break
        if not clash:
            kept.append(d)
    return kept


def _sample_redness(frame_bgr: np.ndarray, ink: np.ndarray,
                    box: Tuple[int, int, int, int]) -> Optional[bool]:
    x, y, w, h = box
    sub_ink = ink[y:y + h, x:x + w]
    sub_bgr = frame_bgr[y:y + h, x:x + w]
    if sub_ink.size == 0 or sub_bgr.size == 0:
        return None
    pts = sub_bgr[sub_ink > 0]
    if pts.size == 0:
        return None
    b, g, r = (float(pts[:, i].mean()) for i in range(3))
    if r > g * 1.28 and r > b * 1.28 and r > 60:
        return True
    return False


# ---------------------------------------------------------------- detector


class CardDetector:
    """Turns a BGR frame into a list of recognised rank glyphs."""

    def __init__(self, store: TemplateStore, cfg: Optional[DetectConfig] = None,
                 method: str = "components") -> None:
        self._store = store
        self.cfg = cfg or DetectConfig()
        self.method = method
        # Resized+blurred templates keyed by (template, target size). Candidates
        # in a frame are near-identical in size, so this hits almost every time.
        self._cache: Dict = {}

    @property
    def store(self) -> TemplateStore:
        return self._store

    @store.setter
    def store(self, value: TemplateStore) -> None:
        self._store = value
        self._cache.clear()

    def scales(self) -> List[float]:
        c = self.cfg
        if not c.multi_scale:
            return list(c.scales) or [1.0]
        steps = max(1, int(c.scale_steps))
        if steps == 1:
            return [1.0]
        return [c.scale_min + (c.scale_max - c.scale_min) * i / (steps - 1)
                for i in range(steps)]

    def detect(self, frame_bgr: np.ndarray, want_debug: bool = False) -> FrameResult:
        t0 = cv2.getTickCount()
        if self.store.is_empty:
            return FrameResult([], None, None, 0, 0.0)

        ink, card_mask = preprocess(frame_bgr, self.cfg)
        if self.method == "sweep":
            dets, n_cand = self._detect_sweep(ink)
        else:
            dets, n_cand = self._detect_components(ink, card_mask)

        dets = _nms(dets, self.cfg.nms_overlap)
        if self.cfg.use_colour:
            for d in dets:
                d.is_red = _sample_redness(frame_bgr, ink, d.box)

        elapsed = (cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000.0
        return FrameResult(
            detections=dets,
            ink=ink if want_debug else None,
            card_mask=card_mask if want_debug else None,
            candidates=n_cand,
            elapsed_ms=elapsed,
        )

    # -- method 1: connected components --------------------------------

    def _detect_components(self, ink: np.ndarray,
                           card_mask: Optional[np.ndarray] = None
                           ) -> Tuple[List[Detection], int]:
        lo, hi = self.cfg.glyph_min_h, self.cfg.glyph_max_h
        boxes = _component_boxes(ink, lo, hi)
        boxes = boxes + _merge_horizontal(boxes, hi)
        if card_mask is not None:
            boxes = self._filter_by_card_shape(boxes, card_mask)
        dets: List[Detection] = []
        if len(self._cache) > 4000:
            self._cache.clear()
        for (x, y, w, h) in boxes:
            crop = ink[y:y + h, x:x + w]
            rank, score = _classify(crop, self._store, self.cfg.match_threshold,
                                    self._cache)
            if rank is not None:
                dets.append(Detection(rank=rank, score=score, x=x, y=y, w=w, h=h,
                                      method="components"))
        return dets, len(boxes)

    def _filter_by_card_shape(self, boxes: List[Tuple[int, int, int, int]],
                              card_mask: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Keep only glyphs whose surrounding light region is shaped like a card.

        Text on a bright UI panel or a chip button is the main source of phantom
        cards. A real index sits on a surface that is several glyph-heights tall,
        which buttons and single-line labels are not.
        """
        cfg = self.cfg
        if cfg.min_card_height_ratio <= 0 and cfg.index_top_fraction <= 0:
            return boxes
        num, labels, stats, _cent = cv2.connectedComponentsWithStats(card_mask, 8)
        if num <= 1:
            return boxes

        kept: List[Tuple[int, int, int, int]] = []
        mh, mw = labels.shape[:2]
        for (x, y, w, h) in boxes:
            cy = min(mh - 1, max(0, y + h // 2))
            cx = min(mw - 1, max(0, x + w // 2))
            label = int(labels[cy, cx])
            if label == 0:
                # Glyph centre fell on ink rather than card surface; look just
                # left of it, which is card background for any corner index.
                probe = min(mw - 1, max(0, x - 2))
                label = int(labels[cy, probe])
            if label == 0:
                kept.append((x, y, w, h))
                continue
            card_h = int(stats[label, cv2.CC_STAT_HEIGHT])
            card_top = int(stats[label, cv2.CC_STAT_TOP])
            if cfg.min_card_height_ratio > 0 and card_h < h * cfg.min_card_height_ratio:
                continue
            if cfg.index_top_fraction > 0:
                rel = (y - card_top) / float(max(1, card_h))
                if rel > cfg.index_top_fraction:
                    continue
            kept.append((x, y, w, h))
        return kept

    # -- method 2: sliding template sweep ------------------------------

    def _detect_sweep(self, ink: np.ndarray) -> Tuple[List[Detection], int]:
        img = ink.astype(np.float32)
        dets: List[Detection] = []
        scales = self.scales()
        n_tpl = 0
        ih, iw = ink.shape[:2]
        for rank in RANKS:
            for tpl in self.store.templates[rank]:
                for _s, mask in scaled_variants(tpl.mask, scales):
                    th, tw = mask.shape[:2]
                    if th >= ih or tw >= iw:
                        continue
                    n_tpl += 1
                    res = cv2.matchTemplate(img, mask.astype(np.float32),
                                            cv2.TM_CCOEFF_NORMED)
                    ys, xs = np.where(res >= self.cfg.match_threshold)
                    for py, px in zip(ys.tolist(), xs.tolist()):
                        dets.append(Detection(rank=rank, score=float(res[py, px]),
                                              x=int(px), y=int(py), w=tw, h=th,
                                              method="sweep"))
        return dets, n_tpl

    # -- calibration ----------------------------------------------------

    def suggest_glyph_height_range(self, tolerance: float = 0.28
                                   ) -> Optional[Tuple[int, int]]:
        """A glyph-height window derived from the trained templates.

        Every rank index on a given table is drawn at the same size, whereas
        chip values, bet amounts and other bright UI text are not. Narrowing the
        height window to what the templates were captured at is the single most
        effective way to stop the interface being counted as cards. It does cost
        the scale invariance, so it is opt-in.
        """
        heights = [t.mask.shape[0] for t in self._store.iter_templates()]
        if not heights:
            return None
        median = float(np.median(heights))
        lo = max(6, int(round(median * (1.0 - tolerance))))
        hi = max(lo + 2, int(round(median * (1.0 + tolerance))))
        return lo, hi

    def calibrate_scale(self, frame_bgr: np.ndarray) -> Optional[float]:
        """Best single scale for ``sweep`` mode, judged on one frame."""
        ink, _ = preprocess(frame_bgr, self.cfg)
        best, best_total = None, -1.0
        original = (self.cfg.multi_scale, list(self.cfg.scales))
        try:
            self.cfg.multi_scale = False
            for s in np.linspace(0.6, 1.8, 13):
                self.cfg.scales = [float(s)]
                dets, _ = self._detect_sweep(ink)
                total = sum(d.score for d in _nms(dets, self.cfg.nms_overlap))
                if total > best_total:
                    best_total, best = total, float(s)
        finally:
            self.cfg.multi_scale, self.cfg.scales = original
        return best


def draw_overlay(frame_bgr: np.ndarray, dets: Sequence[Detection],
                 counted: Optional[Dict[Tuple[int, int], bool]] = None) -> np.ndarray:
    """Annotate a frame with detection boxes, for the debug view."""
    out = frame_bgr.copy()
    for d in dets:
        colour = (60, 220, 90) if d.score >= 0.85 else (60, 200, 240)
        cv2.rectangle(out, (d.x, d.y), (d.x + d.w, d.y + d.h), colour, 2)
        label = f"{d.rank} {d.score:.2f}"
        cv2.putText(out, label, (d.x, max(12, d.y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    return out
