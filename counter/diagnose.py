"""Self-diagnosis: find the exact stage where recognition gives up.

"Nothing happens" can mean any of half a dozen things -- the capture is looking
at the wrong pixels, no templates exist, the ink threshold is wrong for this
table's colours, the glyph-height window excludes the real indices, or the
matches are landing just under the threshold. Each has a different fix and they
are indistinguishable from the outside.

This module walks the pipeline stage by stage on a real frame, reports what
survived each step, and names the first stage that broke along with what to do
about it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import DATA_DIR, AppConfig
from .counting import RANKS
from .detection import (
    MAX_GLYPH_H, MIN_GLYPH_H, CardDetector, _component_boxes, _merge_horizontal,
    glyph_score, preprocess,
)
from .templates import TemplateStore

DIAG_DIR = DATA_DIR / "diagnostics"

OK, WARN, FAIL, INFO = "ok", "warn", "fail", "info"


@dataclass
class Stage:
    name: str
    state: str
    detail: str
    fix: str = ""

    @property
    def icon(self) -> str:
        return {OK: "✓", WARN: "!", FAIL: "✗", INFO: "·"}.get(self.state, "?")


@dataclass
class Report:
    stages: List[Stage] = field(default_factory=list)
    verdict: str = ""
    fix: str = ""
    artifacts: List[Path] = field(default_factory=list)
    numbers: Dict[str, object] = field(default_factory=dict)

    def add(self, name: str, state: str, detail: str, fix: str = "") -> Stage:
        s = Stage(name, state, detail, fix)
        self.stages.append(s)
        return s

    @property
    def failed(self) -> Optional[Stage]:
        for s in self.stages:
            if s.state == FAIL:
                return s
        return None

    def as_text(self) -> str:
        lines = ["Card counter diagnostics", "=" * 46]
        for s in self.stages:
            lines.append(f"[{s.icon}] {s.name}: {s.detail}")
            if s.fix and s.state in (FAIL, WARN):
                lines.append(f"      -> {s.fix}")
        lines.append("")
        lines.append(f"VERDICT: {self.verdict}")
        if self.fix:
            lines.append(f"FIX: {self.fix}")
        if self.artifacts:
            lines.append("")
            lines.append("Saved for inspection:")
            for p in self.artifacts:
                lines.append(f"  {p}")
        return "\n".join(lines)


def _pct(part: int, whole: int) -> float:
    return 100.0 * part / max(1, whole)


def _overlaps(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int],
              frac: float = 0.5) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter > 0 and inter / float(min(aw * ah, bw * bh)) >= frac


def _primary_candidates(candidates):
    """Drop boxes swallowed by a larger candidate.

    Those are the pieces of a merged glyph -- the '1' and '0' of a ten. Counting
    them separately double-counts, and a lone '0' scores as a diamond, which is
    enough to make the rank/suit balance check fire on a healthy frame.
    """
    out = []
    for box in candidates:
        if any(other is not box and _overlaps(box, other, 0.9)
               and other[2] * other[3] > box[2] * box[3]
               for other in candidates):
            continue
        out.append(box)
    return out


def _count_suit_matches(candidates, ink, store: TemplateStore,
                        threshold: float) -> int:
    """Candidates that are more like a suit than like any rank.

    Uses the same rule the detector applies, otherwise a rank that merely
    resembles a suit gets tallied on both sides and the balance check cries
    wolf on a perfectly healthy frame.
    """
    suits = list(store.rejects.get("_suit", []))
    if not suits:
        return 0
    primary = _primary_candidates(candidates)
    if not primary:
        return 0
    # Ranks and suits on one table are all about the same size. Specks a
    # fraction of that -- gaps in banner text, anti-aliasing crumbs -- can score
    # highly against a small suit template, so hold them to a size floor.
    median_h = float(np.median([b[3] for b in primary]))
    floor = max(4.0, median_h * 0.5)

    seen = []
    for box in primary:
        x, y, w, h = box
        if h < floor:
            continue
        crop = ink[y:y + h, x:x + w]
        if crop.size == 0:
            continue
        best_suit = max(glyph_score(crop, t.mask) for t in suits)
        if best_suit < threshold:
            continue
        best_rank = -1.0
        for rank in RANKS:
            for tpl in store.templates[rank]:
                best_rank = max(best_rank, glyph_score(crop, tpl.mask))
        if best_suit < best_rank:
            continue                      # it is a rank, not a suit
        if not any(_overlaps(box, prev, 0.5) for prev in seen):
            seen.append(box)
    return len(seen)


def _unexplained_candidates(candidates, detections, ink, store: TemplateStore,
                            threshold: float):
    """Glyph-sized blobs that are neither a recognised rank nor a known reject.

    Boxes swallowed by a larger candidate are ignored -- those are the pieces of
    a merged glyph such as the '1' and '0' of a ten, and are explained by it.
    """
    det_boxes = [(d.x, d.y, d.w, d.h) for d in detections]
    out = []
    for box in candidates:
        if any(_overlaps(box, db) for db in det_boxes):
            continue
        if any(box != other and _overlaps(box, other, 0.9)
               and other[2] * other[3] > box[2] * box[3]
               for other in candidates):
            continue
        x, y, w, h = box
        crop = ink[y:y + h, x:x + w]
        if crop.size == 0:
            continue
        best_reject = -1.0
        for tpl in store.iter_rejects():
            best_reject = max(best_reject, glyph_score(crop, tpl.mask))
        if best_reject >= threshold - 0.10:
            continue          # a suit pip or other trained clutter
        out.append(box)
    return out


def _check_capture(rep: Report, frame: Optional[np.ndarray],
                   cfg: AppConfig) -> bool:
    """Shared first stages. Returns False when there is nothing to look at."""
    if frame is None or frame.size == 0:
        rep.add("Capture", FAIL, "no frame was captured",
                "Check Setup → Monitor, then re-select the region.")
        rep.verdict = "Screen capture is not returning any pixels."
        rep.fix = "Pick the monitor showing the game, then Select region."
        return False

    h, w = frame.shape[:2]
    region = cfg.capture.region
    where = (f"{w}×{h} region at ({region[0]}, {region[1]})" if region
             else f"{w}×{h}, whole monitor {cfg.capture.monitor}")
    if w < 200 or h < 150:
        rep.add("Capture", FAIL, f"{where} — far too small",
                "Re-select a region covering the whole table.")
    elif region is None:
        rep.add("Capture", WARN, where,
                "The whole monitor is being captured. Selecting just the table "
                "makes reading cheaper and less ambiguous — Setup → Select region.")
    else:
        rep.add("Capture", OK, where)
    rep.numbers["frame"] = [w, h]

    variety = int(np.std(frame))
    if variety < 6:
        rep.add("Frame content", FAIL,
                f"the frame is almost a flat colour (std {variety})",
                "The capture is pointed at empty desktop, a black window, or a "
                "hardware-accelerated surface that does not screenshot. Try "
                "windowed mode, or disable hardware acceleration in the browser.")
        return False
    rep.add("Frame content", OK, f"looks like real content (std {variety})")
    return True


def diagnose_gemini(frame: Optional[np.ndarray], cfg: AppConfig, reader,
                    book=None, save_artifacts: bool = True) -> Report:
    """Diagnose the Gemini reading path by actually taking a reading."""
    rep = Report()
    rep.numbers["mode"] = "gemini"

    if not _check_capture(rep, frame, cfg):
        if save_artifacts and frame is not None:
            _save(rep, frame, None, None, None)
        return rep

    # -- the two things that stop it before it starts
    if not reader.sdk_available():
        rep.add("Gemini SDK", FAIL, "the google-genai package is not installed",
                "Run:  pip install google-genai   then restart the app.")
    else:
        rep.add("Gemini SDK", OK, "google-genai is installed")

    if not reader.api_key:
        rep.add("API key", FAIL, "no key configured",
                "Paste a Gemini API key into Setup → Screen reading, or set the "
                "GEMINI_API_KEY environment variable and restart. Nothing is "
                "read, and nothing is counted, until there is a key.")
    else:
        tail = reader.api_key[-4:] if len(reader.api_key) > 4 else "…"
        rep.add("API key", OK, f"present (ending {tail}), model {reader.model}")

    if not reader.ready:
        rep.verdict = "Gemini cannot run: " + reader.unavailable_reason()
        rep.fix = reader.unavailable_reason()
        if save_artifacts:
            _save(rep, frame, None, None, None)
        return rep

    # -- take a real reading, which is the only way to know
    result = reader.read(frame)
    if not result.state.ok:
        rep.add("Live read", FAIL, result.state.note or "the read failed",
                "If this mentions an API key or permission, the key is wrong or "
                "the model name is not available to it. If it mentions quota or "
                "rate, wait and retry. If it mentions network, check the "
                "connection.")
        rep.verdict = f"Gemini could not read the table: {result.state.note}"
        rep.fix = "Fix the error above, then press the button again."
        if save_artifacts:
            _save(rep, frame, None, None, None)
        return rep

    rep.add("Live read", OK,
            f"answered in {result.latency_ms:.0f} ms "
            f"({result.input_tokens} in / {result.output_tokens} out tokens)")
    rep.numbers["latency_ms"] = round(result.latency_ms)

    # -- what it actually saw
    state = result.state
    cards = sum(len(h.cards) for h in state.hands)
    if state.is_empty:
        rep.add("What Gemini saw", WARN, "no cards on the table",
                "If cards were dealt when you pressed the button, the capture "
                "region may not cover them, or the model did not recognise the "
                "layout. Try again mid-hand with the region on the table.")
    else:
        rep.add("What Gemini saw", OK,
                f"{cards} card(s) in {len(state.hands)} hand(s) — {state.describe()}")
    rep.numbers["hands"] = len(state.hands)
    rep.numbers["cards_seen"] = cards

    dealer = [h for h in state.hands if h.key == "dealer"]
    if cards and not dealer:
        rep.add("Hand structure", WARN, "no dealer hand was identified",
                "Every round has one. If the dealer's cards are being reported "
                "as a player hand the count is still right, but round detection "
                "leans on hand sizes, so keep the whole table in the region.")
    elif dealer:
        rep.add("Hand structure", OK,
                f"dealer plus {len(state.hands) - 1} player hand(s)")

    # -- bookkeeping
    if book is not None:
        rep.add("Round bookkeeping", OK if book.reads else INFO,
                f"{book.reads} reading(s) so far, {book.rounds} completed "
                f"round(s), {book.cards_this_round} card(s) in the current round")
        rep.numbers["rounds"] = book.rounds

    if reader.cooling_down:
        rep.add("Rate limit", WARN,
                f"backing off for another {reader.cooldown_remaining():.0f}s "
                f"after {reader.stats.rate_limited} rate-limited call(s)",
                "Free API tiers allow only a few requests a minute, which a "
                "dealing table can exceed. Enabling billing on the key raises "
                "the limit sharply and costs roughly $0.25 per 1000 reads.")

    stats = reader.stats
    if stats.calls:
        rate = 100.0 * stats.failures / stats.calls
        state_ = WARN if rate > 10 else OK
        cost = stats.estimated_cost(cfg.reader.price_per_m_input,
                                    cfg.reader.price_per_m_output)
        rep.add("Session so far", state_,
                f"{stats.calls} reads, {stats.failures} failed ({rate:.0f}%), "
                f"{stats.avg_ms:.0f} ms average, about ${cost:.3f} spent",
                "" if state_ == OK else
                f"Recent error: {stats.last_error}")

    if save_artifacts:
        _save(rep, frame, None, None, None)

    if rep.failed is None:
        rep.verdict = (f"Gemini is reading the table: {state.describe()}"
                       if not state.is_empty else
                       "Gemini answered, but saw no cards in this frame.")
        rep.fix = ("If the count is still wrong, note what was actually on the "
                   "table when you pressed the button and compare it with the "
                   "line above — that shows exactly what the model reported."
                   if not state.is_empty else
                   "Press the button again while a hand is on the table.")
    else:
        rep.verdict = f"Stopped at: {rep.failed.name} — {rep.failed.detail}"
        rep.fix = rep.failed.fix
    return rep


def _save(rep: Report, frame, ink, card_mask, annotated) -> None:
    """Write whatever images we have for this run into data/diagnostics."""
    try:
        DIAG_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for suffix, img in (("frame", frame), ("ink", ink),
                            ("cardmask", card_mask), ("annotated", annotated)):
            if img is None:
                continue
            path = DIAG_DIR / f"{stamp}-{suffix}.png"
            ok, buf = cv2.imencode(".png", img)
            if ok:
                buf.tofile(str(path))
                rep.artifacts.append(path)
        (DIAG_DIR / f"{stamp}-report.txt").write_text(
            rep.as_text(), encoding="utf-8")
    except OSError:
        pass


def diagnose(frame: Optional[np.ndarray], cfg: AppConfig, store: TemplateStore,
             profile_name: str = "none", fps: float = 0.0,
             save_artifacts: bool = True) -> Report:
    """Run the template pipeline on one frame and report where it stops."""
    rep = Report()
    rep.numbers["mode"] = "templates"

    if not _check_capture(rep, frame, cfg):
        return rep
    h, w = frame.shape[:2]

    # -- 2. templates --------------------------------------------------
    missing = store.missing_ranks()
    if store.is_empty:
        rep.add("Templates", FAIL, f"no rank templates (profile: {profile_name})",
                "Open Train templates…, load a few screenshots, label the ranks "
                "and suits, then Save as table profile. Nothing is counted until "
                "templates exist.")
    elif missing:
        rep.add("Templates", WARN,
                f"{store.total} templates, missing: {', '.join(missing)}",
                "Those ranks can never be counted. Label them in the trainer.")
    else:
        rep.add("Templates", OK,
                f"{store.total} rank templates + {store.reject_total} rejects "
                f"(profile: {profile_name})")
    if store.total and store.reject_total == 0:
        rep.add("Suit rejects", WARN, "no suit templates trained",
                "Press S on each suit symbol in the trainer, or suit pips get "
                "counted as cards.")
    rep.numbers["templates"] = store.total
    rep.numbers["rejects"] = store.reject_total

    # -- 3. ink mask ---------------------------------------------------
    t0 = time.perf_counter()
    ink, card_mask = preprocess(frame, cfg.detect)
    pre_ms = (time.perf_counter() - t0) * 1000
    ink_px = int(np.count_nonzero(ink))
    card_px = int(np.count_nonzero(card_mask))
    total_px = w * h

    if card_px == 0:
        rep.add("Card surfaces", FAIL,
                f"no light regions big enough to be a card "
                f"(brightness ≥ {cfg.detect.min_card_brightness}, "
                f"area ≥ {cfg.detect.min_card_area}px)",
                "If the cards are dark or tinted, lower 'Card brightness'. If "
                "the table is small on screen, lower min_card_area in "
                "settings.json. Also confirm the region actually covers the cards.")
    else:
        rep.add("Card surfaces", OK,
                f"{_pct(card_px, total_px):.1f}% of the frame is card-like "
                f"({card_px:,}px)")

    if ink_px == 0:
        rep.add("Ink", FAIL, "no dark pixels found on any card surface",
                "Raise 'Ink bias', or lower 'Card brightness'. Use the trainer's "
                "'Show ink mask' to tune until the rank glyphs are solid white.")
    else:
        rep.add("Ink", OK, f"{ink_px:,} ink pixels ({_pct(ink_px, total_px):.2f}%)")
    rep.numbers["ink_px"] = ink_px
    rep.numbers["card_px"] = card_px

    # -- 4. candidates -------------------------------------------------
    wide = _component_boxes(ink, MIN_GLYPH_H, MAX_GLYPH_H)
    wide = wide + _merge_horizontal(wide, MAX_GLYPH_H)
    lo, hi = cfg.detect.glyph_min_h, cfg.detect.glyph_max_h
    narrow = _component_boxes(ink, lo, hi)
    narrow = narrow + _merge_horizontal(narrow, hi)

    heights = sorted(b[3] for b in wide)
    hist = ""
    if heights:
        hist = (f"heights {heights[0]}–{heights[-1]}px, "
                f"median {int(np.median(heights))}px")

    if not wide:
        rep.add("Glyph candidates", FAIL,
                "no glyph-shaped blobs anywhere in the ink mask",
                "The ink mask is not isolating the card indices. Tune it in the "
                "trainer with 'Show ink mask' ticked.")
    elif not narrow:
        rep.add("Glyph candidates", FAIL,
                f"{len(wide)} blobs exist ({hist}) but ZERO fall inside the "
                f"configured glyph-height window of {lo}–{hi}px",
                f"This is the classic cause of a frozen count. Widen the window "
                f"in Setup → 'Rank glyph height', or press 'Match my templates' "
                f"again at the size you actually play at. Your glyphs look about "
                f"{int(np.median(heights))}px tall.")
    else:
        state = OK if len(narrow) >= 2 else WARN
        rep.add("Glyph candidates", state,
                f"{len(narrow)} inside the {lo}–{hi}px window "
                f"({len(wide)} total, {hist})",
                "" if state == OK else
                "Very few candidates — is a hand actually dealt on screen?")
    rep.numbers["candidates_wide"] = len(wide)
    rep.numbers["candidates_window"] = len(narrow)
    rep.numbers["glyph_heights"] = heights[:40]

    # -- 5. classification ---------------------------------------------
    detections = []
    near_misses: List[Tuple[str, float, Tuple[int, int]]] = []
    if narrow and not store.is_empty:
        detector = CardDetector(store, cfg.detect)
        result = detector.detect(frame, want_debug=True)
        detections = result.detections

        if not detections:
            # How close did the best candidate get?
            best_overall = 0.0
            for (x, y, bw, bh) in narrow[:60]:
                crop = ink[y:y + bh, x:x + bw]
                best_rank, best_score = None, -1.0
                for rank in RANKS:
                    for tpl in store.templates[rank]:
                        s = glyph_score(crop, tpl.mask)
                        if s > best_score:
                            best_score, best_rank = s, rank
                if best_rank:
                    near_misses.append((best_rank, best_score, (bw, bh)))
                    best_overall = max(best_overall, best_score)
            near_misses.sort(key=lambda t: -t[1])
            top = ", ".join(f"{r}@{s:.2f}" for r, s, _ in near_misses[:6]) or "none"
            thr = cfg.detect.match_threshold
            if best_overall >= thr - 0.12:
                rep.add("Recognition", FAIL,
                        f"nothing matched; best scores were {top} "
                        f"against a threshold of {thr:.2f}",
                        f"So close that the templates are nearly right. Lower "
                        f"'Match threshold' to about {max(0.55, best_overall - 0.03):.2f}, "
                        f"or label a few more samples of the ranks that are missing.")
            else:
                rep.add("Recognition", FAIL,
                        f"nothing matched; best scores were {top} "
                        f"against a threshold of {thr:.2f}",
                        "The templates do not describe this table's card art. "
                        "Retrain from screenshots of THIS table — the starter set "
                        "and profiles from other sites will not transfer.")
        else:
            counts: Dict[str, int] = {}
            for d in detections:
                counts[d.rank] = counts.get(d.rank, 0) + 1
            summary = ", ".join(f"{k}×{v}" for k, v in sorted(counts.items()))
            rep.add("Recognition", OK,
                    f"{len(detections)} cards read: {summary}")

            # Partial loss is the dangerous failure: the count keeps moving, so
            # nothing looks broken, but it is quietly wrong. Anything glyph-sized
            # that is neither a rank nor a known reject may be a dropped card.
            unexplained = _unexplained_candidates(narrow, detections, ink, store,
                                                  cfg.detect.match_threshold)
            share = _pct(len(unexplained), len(narrow))
            if len(unexplained) >= 2 and share > 25.0:
                sizes = ", ".join(f"{w_}×{h_}" for _x, _y, w_, h_ in unexplained[:6])
                rep.add("Unread glyphs", WARN,
                        f"{len(unexplained)} of {len(narrow)} candidates "
                        f"({share:.0f}%) are neither a rank nor a trained reject "
                        f"— sizes {sizes}",
                        "Some cards are probably being missed while others read "
                        "fine, which quietly corrupts the count. Open the trainer, "
                        "press 'Test recognition' on a shot, and label whatever is "
                        "left unboxed.")
            else:
                rep.add("Unread glyphs", OK,
                        f"{len(unexplained)} of {len(narrow)} candidates "
                        f"unaccounted for ({share:.0f}%)")

            # Every card carries a rank *and* a suit. Suits outnumbering ranks
            # means cards are on screen whose rank never survived the ink stage
            # -- the one partial failure a single frame can still expose.
            suits = _count_suit_matches(narrow, ink, store,
                                        cfg.detect.match_threshold)
            if suits and suits > len(detections):
                rep.add("Rank vs suit balance", WARN,
                        f"{suits} suit symbols but only {len(detections)} ranks "
                        f"read — about {suits - len(detections)} card(s) on screen "
                        f"are not being counted",
                        "The ranks on those cards are being lost before matching. "
                        "Nudge 'Ink bias' up a little and re-run this check; the "
                        "two numbers should agree.")
            elif suits:
                rep.add("Rank vs suit balance", OK,
                        f"{suits} suits and {len(detections)} ranks — consistent")
    elif store.is_empty:
        rep.add("Recognition", INFO, "skipped — no templates to match against")
    else:
        rep.add("Recognition", INFO, "skipped — no candidates to classify")
    rep.numbers["detections"] = len(detections)

    # -- 6. counting cadence -------------------------------------------
    need = cfg.track.min_hits
    if fps > 0:
        seconds = need / fps
        state = OK if seconds <= 1.2 else WARN
        rep.add("Counting cadence", state,
                f"a card must hold still for {need} frames at {fps:.1f} fps "
                f"= {seconds:.1f}s before it counts",
                "" if state == OK else
                "Raise 'Frames / second' or lower 'Confirm frames', or cards "
                "dealt quickly will be missed.")
    else:
        rep.add("Counting cadence", INFO,
                f"{need} confirm frames at {cfg.capture.fps:.1f} fps configured")

    # -- artifacts ------------------------------------------------------
    if save_artifacts:
        from .detection import draw_overlay
        _save(rep, frame, ink, card_mask, draw_overlay(frame, detections))

    # -- verdict ---------------------------------------------------------
    first = rep.failed
    if first is not None:
        rep.verdict = f"Stopped at: {first.name} — {first.detail}"
        rep.fix = first.fix
    elif detections:
        rep.verdict = (f"The pipeline is working: {len(detections)} cards read "
                       f"from this frame in {pre_ms:.0f} ms of preprocessing.")
        rep.fix = ("If the count still does not move, the cards are being read "
                   "but not confirmed — check 'Counting cadence' above, and make "
                   "sure the table clears between rounds so positions are freed.")
    else:
        rep.verdict = "No cards were on screen in this frame."
        rep.fix = "Run the diagnosis again with a hand dealt and visible."
    return rep
