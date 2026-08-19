"""The capture → identify → detect → track → count worker.

Runs on its own QThread and talks to the UI purely through signals, so the
interface never blocks on a screen grab or a template match. All mutations of
the shoe go through a lock because the UI thread can add or undo cards by hand
while the worker is running.

Table identification happens here too: the first few frames after a start or a
region change are blended into a fingerprint, matched against the local profile
store and then the remote registry, and the winning profile's templates and
detection settings are applied automatically. That is what removes setup for
tables somebody has already covered.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace
from typing import List, Optional

from PyQt6.QtCore import QThread, pyqtSignal

from . import fingerprint as fp
from . import irl
from .camera import CameraCapture
from .capture import ScreenCapture
from .cards import (annotate as annotate_cards, group_into_hands,
                    reading_zoom, scan_zoomed)
from .config import AppConfig
from .counting import BetRamp, CountSnapshot, Shoe
from .detection import CardDetector
from .env import api_key_from_env
from .llm_reader import ChangeGate, GeminiTableReader
from .quality import SharpnessGate
from .profiles import (
    Profile, ProfileStore, RemoteRegistry, ensure_starter_profile,
    migrate_legacy_templates,
)
from .table_state import RoundBook, TableState
from .templates import TemplateStore
from .tracker import CardEvent, CardTracker


@dataclass
class EngineStats:
    fps: float = 0.0
    detect_ms: float = 0.0
    detections: int = 0
    candidates: int = 0
    tracks: int = 0
    rounds: int = 0
    frames: int = 0
    templates: int = 0        # 0 means nothing can ever be recognised
    identified: bool = False
    mode: str = "templates"
    reads: int = 0            # gemini: calls made
    read_failures: int = 0
    read_ms: float = 0.0
    cost: float = 0.0
    table: str = ""           # gemini: what the model last reported


def build_shoe(cfg: AppConfig) -> Shoe:
    g = cfg.game
    ramp = BetRamp(
        unit_size=g.unit_size,
        min_units=g.min_units,
        max_units=g.max_units,
        spread_start_tc=g.spread_start_tc,
        units_per_tc=g.units_per_tc,
        wong_out_below=g.wong_out_below,
    )
    return Shoe(
        decks=g.decks,
        ramp=ramp,
        base_edge_pct=g.base_edge_pct,
        edge_per_tc_pct=g.edge_per_tc_pct,
        true_count_rounding=g.true_count_rounding,
    )


class CountEngine(QThread):
    snapshot_ready = pyqtSignal(object)     # CountSnapshot
    cards_counted = pyqtSignal(object)      # List[CardEvent]
    debug_frame = pyqtSignal(object)        # np.ndarray (BGR)
    stats_ready = pyqtSignal(object)        # EngineStats
    status = pyqtSignal(str)
    failed = pyqtSignal(str)
    profile_changed = pyqtSignal(object, float, str)  # profile, confidence, why
    table_read = pyqtSignal(object)         # TableState, for the live-hand advice

    def __init__(self, cfg: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.lock = threading.RLock()
        self.shoe = build_shoe(cfg)

        self.profile_store = ProfileStore().load()
        migrated = migrate_legacy_templates(self.profile_store)
        if migrated is not None and cfg.profiles.active is None:
            cfg.profiles.active = migrated.id
        # Always have something to fall back on, so a fresh install counts from
        # the first hand instead of demanding a labelling session first.
        self.fallback_profile = ensure_starter_profile(self.profile_store)
        self.registry = RemoteRegistry(cfg.profiles.registry_url)
        self.active_profile: Optional[Profile] = None
        self.last_fingerprint: Optional[fp.TableFingerprint] = None

        self.store = TemplateStore(self._initial_template_dir()).load()
        self.detector = CardDetector(self.store, cfg.detect)
        self.tracker = CardTracker(cfg.track)
        self.capture = self._make_capture()

        self._running = False
        self._paused = False
        self._reconfigure = threading.Event()
        self._rebuild_capture = threading.Event()
        self._want_debug = cfg.ui.show_debug_view
        self._identify_frames: List = []
        self._identify_pending = cfg.profiles.auto_identify
        self._identify_countdown = 0
        self.stats = EngineStats()

        # -- Gemini reading path
        import os
        self.reader = GeminiTableReader(
            api_key=cfg.reader.api_key or api_key_from_env(),
            model=(cfg.reader.model or os.environ.get("GEMINI_MODEL", "")
                   or "gemini-2.5-flash"),
            max_width=cfg.reader.max_width,
        )
        self.gate = ChangeGate(sensitivity=cfg.reader.sensitivity,
                               min_interval=cfg.reader.min_interval,
                               max_interval=cfg.reader.max_interval)
        self.book = self._new_book()
        self.quality = SharpnessGate()
        # How much the frame is enlarged before reading, learned from the cards
        # actually on the table and re-measured occasionally so it does not
        # flicker between readings.
        self._zoom = 1.0
        self._zoom_checked = 0.0
        self.last_table_state: Optional[TableState] = None
        # Screen rectangles belonging to this app, blanked out of every frame.
        # The HUD floats over the game, so without this the counter reads its
        # own output: the count changes the HUD, the HUD changes the count.
        self.exclusion_rects: List[tuple] = []

        if cfg.profiles.active:
            prof = self.profile_store.get(cfg.profiles.active)
            if prof is not None:
                self.active_profile = prof
        if self.active_profile is None and self.fallback_profile is not None:
            self.active_profile = self.fallback_profile

    def _initial_template_dir(self):
        if self.cfg.profiles.active:
            prof = self.profile_store.get(self.cfg.profiles.active)
            if prof is not None and prof.path is not None:
                return prof.template_dir
        if self.fallback_profile is not None:
            return self.fallback_profile.template_dir
        return self.cfg.template_dir()

    # -- control -------------------------------------------------------

    def stop(self) -> None:
        self._running = False
        self.requestInterruption()

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        self.status.emit("Paused" if paused else "Watching")

    @property
    def paused(self) -> bool:
        return self._paused

    def set_debug(self, enabled: bool) -> None:
        self._want_debug = enabled

    def reconfigure_capture(self) -> None:
        """Pick up a changed monitor/region on the next loop iteration."""
        self._reconfigure.set()
        if self.cfg.profiles.reidentify_on_region_change and self.cfg.profiles.auto_identify:
            self.identify_now()

    def reload_templates(self) -> None:
        with self.lock:
            directory = (self.active_profile.template_dir
                         if self.active_profile is not None
                         else self.cfg.template_dir())
            self.store = TemplateStore(directory).load()
            self.detector.store = self.store
            self.tracker.reset_round()
        self.status.emit(f"Templates reloaded ({self.store.total} samples)")

    def set_method(self, method: str) -> None:
        with self.lock:
            self.detector.method = method

    # -- where the pixels come from -------------------------------------

    @property
    def using_camera(self) -> bool:
        return self.cfg.capture.is_camera

    def _make_capture(self):
        """A screen grabber or a webcam, whichever the source setting names."""
        if self.cfg.capture.is_camera:
            return CameraCapture(index=self.cfg.capture.camera_index)
        return ScreenCapture(self.cfg.capture.monitor, self.cfg.capture.region)

    @property
    def watching_filmed_table(self) -> bool:
        """Are the cards real ones being filmed, rather than drawn on screen?

        True for a live-dealer stream and for a webcam on a physical table.
        Both are watched through occlusion and motion, and both need the
        reading and round bookkeeping that tolerates it.

        Not true when Gemini is doing the reading: it restates the whole table
        each time but is asked rarely and on demand, so tolerances built for a
        steady stream of frames do not apply to it.
        """
        if self.using_gemini:
            return False
        return self.cfg.capture.is_camera or self.cfg.game.is_filmed

    def _settle_reads(self) -> int:
        """How many readings must agree a round ended before believing it.

        A filmed view wobbles and hands pass over the table, so cards can
        vanish for a frame without anything having happened.
        """
        return 3 if self.watching_filmed_table else 1

    # Cards only change size when the window does, so the zoom is rarely
    # re-derived. The filmed rank floor is strict because a filmed table gets
    # many looks at each card and needs two: measured, it removed all 14 false
    # reads while keeping 233 of 251 true ones.
    ZOOM_INTERVAL = 8.0
    FILMED_RANK_FLOOR = 0.75

    def _detect_cfg(self):
        """Detection settings for this kind of table."""
        cfg = self.cfg.detect
        if not self.watching_filmed_table:
            return cfg
        # Real cards always print the rank above the suit, so the pip test is
        # sound here and is what keeps a studio's interface out of the count.
        return replace(cfg,
                       rank_threshold=max(cfg.rank_threshold,
                                          self.FILMED_RANK_FLOOR),
                       require_suit_pip=True)

    def _reading_zoom(self, frame) -> float:
        """The enlargement to read at, re-measured occasionally.

        Only filmed tables need it: a digital table draws its cards large and
        crisp, and enlarging costs time for nothing.
        """
        if not self.watching_filmed_table:
            return 1.0
        now = time.time()
        if now - self._zoom_checked >= self.ZOOM_INTERVAL:
            self._zoom_checked = now
            try:
                self._zoom = reading_zoom(frame, self.cfg.detect)
            except Exception:
                self._zoom = 1.0
        return self._zoom

    def _new_book(self) -> RoundBook:
        filmed = self.watching_filmed_table
        return RoundBook(settle_reads=self._settle_reads(),
                         # On a filmed table a card must be seen twice before
                         # it counts; there is time for that, and it keeps a
                         # single bad frame out of a count that never revises.
                         confirm_reads=2 if filmed else 1,
                         filmed=filmed)

    def set_table_kind(self, kind: str) -> None:
        """Switch between a filmed table and drawn card art."""
        with self.lock:
            self.cfg.game.table_kind = kind
            self.book = self._new_book()
            self.quality.reset()
            self._zoom = 1.0
            self._zoom_checked = 0.0
        self.status.emit("Reading a live-dealer table" if kind == "live"
                         else "Reading an electronic table — the count cannot "
                              "beat a per-hand shuffle")

    def set_source(self, source: str, camera_index: Optional[int] = None) -> None:
        """Switch between watching the screen and watching a real table."""
        with self.lock:
            self.cfg.capture.source = source
            if camera_index is not None:
                self.cfg.capture.camera_index = int(camera_index)
            self.book = self._new_book()
            self.tracker.reset_all()
            # Sharpness and card size are properties of the source, so what was
            # learned about the old one means nothing for the new one.
            self.quality.reset()
            self._zoom = 1.0
            self._zoom_checked = 0.0
            self.last_table_state = None
        self._rebuild_capture.set()
        self.status.emit("Watching the camera for real cards"
                         if source == "camera" else "Watching the screen")

    # -- reading mode ---------------------------------------------------

    @property
    def using_gemini(self) -> bool:
        # Gemini reads screenshots of an online table; it has nothing to say
        # about a webcam pointed at a real one.
        return self.cfg.reader.mode == "gemini" and not self.using_camera

    def set_reader_mode(self, mode: str) -> None:
        with self.lock:
            self.cfg.reader.mode = mode
            self.book.reset()
            self.tracker.reset_all()
            self.gate.force()
        self.status.emit("Reading with Gemini" if mode == "gemini"
                         else "Reading with local templates")

    def apply_reader_settings(self) -> None:
        r = self.cfg.reader
        with self.lock:
            self.reader.api_key = r.api_key or api_key_from_env()
            self.reader.model = r.model
            self.reader.max_width = r.max_width
            self.gate.sensitivity = r.sensitivity
            self.gate.min_interval = r.min_interval
            self.gate.max_interval = r.max_interval
            self.gate.force()

    def read_now(self) -> None:
        """Force a Gemini read on the next frame."""
        self.gate.force()

    def _mask_own_windows(self, frame):
        """Blank this app's own windows out of the captured frame.

        The overlay HUD sits on top of the game by design, so a whole-monitor
        capture contains it. Reading it back is a feedback loop: its digits
        become cards, which move the count, which redraws the HUD.
        """
        if not self.exclusion_rects:
            return frame
        try:
            bbox = self.capture.bbox
        except Exception:
            return frame
        h, w = frame.shape[:2]
        # The frame may have been downscaled after grabbing.
        sx = w / float(max(1, bbox["width"]))
        sy = h / float(max(1, bbox["height"]))
        out = frame
        for (rx, ry, rw, rh) in self.exclusion_rects:
            x0 = int((rx - bbox["left"]) * sx)
            y0 = int((ry - bbox["top"]) * sy)
            x1 = int(x0 + rw * sx)
            y1 = int(y0 + rh * sy)
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            if x1 > x0 and y1 > y0:
                if out is frame:
                    out = frame.copy()
                out[y0:y1, x0:x1] = 0
        return out

    def _gemini_tick(self, frame, last_stats: float) -> None:
        """One iteration of the Gemini reading path."""
        if not self.reader.ready:
            self.stats = EngineStats(mode="gemini", table=self.reader.unavailable_reason())
            self.status.emit(self.reader.unavailable_reason())
            self.msleep(1200)
            return

        # Check the cooldown before the gate, so a change that arrives while
        # rate limited stays pending instead of being consumed and lost.
        if self.reader.cooling_down:
            wait = self.reader.cooldown_remaining()
            self.stats = EngineStats(
                mode="gemini", reads=self.reader.stats.calls,
                read_failures=self.reader.stats.failures,
                rounds=self.book.rounds, templates=1, identified=True,
                table=f"rate limited — next read in {wait:.0f}s")
            self.msleep(250)
            return

        due, why = self.gate.should_read(frame)
        if self._want_debug:
            self.debug_frame.emit(frame)
        if not due:
            return

        result = self.reader.read(frame)
        if not result.state.ok:
            self.failed.emit(f"Gemini read failed: {result.state.note}")
            # The picture still needs reading; try again once the door reopens.
            self.gate.force()
        else:
            with self.lock:
                delta = self.book.update(result.state)
                for was, now in delta.corrected:
                    self.shoe.remove_card(was)
                    self.shoe.add_card(now)
                for rank in delta.added:
                    self.shoe.add_card(rank)
                snap = self.shoe.snapshot()
            self.last_table_state = result.state

            if delta.added or delta.corrected:
                events = [CardEvent(rank=r, is_red=None, x=0, y=0, score=1.0)
                          for r in delta.added]
                if events:
                    self.cards_counted.emit(events)
                if delta.corrected:
                    fixes = ", ".join(f"{a}→{b}" for a, b in delta.corrected)
                    self.status.emit(f"Corrected an earlier reading: {fixes}")
            self.snapshot_ready.emit(snap)
            self.table_read.emit(result.state)

        stats = self.reader.stats
        self.stats = EngineStats(
            mode="gemini",
            reads=stats.calls,
            read_failures=stats.failures,
            read_ms=result.latency_ms,
            cost=stats.estimated_cost(self.cfg.reader.price_per_m_input,
                                      self.cfg.reader.price_per_m_output),
            rounds=self.book.rounds,
            detections=(len(result.state.hands) if result.state.ok else 0),
            table=(result.state.describe() if result.state.ok
                   else result.state.note),
            templates=1,          # not template-driven, but not "nothing to do"
            identified=True,
        )

    # -- profiles ------------------------------------------------------

    def identify_now(self) -> None:
        """Re-run table identification over the next few frames."""
        with self.lock:
            self._identify_frames = []
            self._identify_pending = True
            self._identify_countdown = 0

    def set_active_profile(self, profile_id: Optional[str],
                           frame_size: Optional[tuple] = None) -> None:
        """Pin a profile by hand, or pass None to go back to auto-identify."""
        with self.lock:
            self.cfg.profiles.active = profile_id
            if profile_id is None:
                self.active_profile = None
                self.cfg.profiles.auto_identify = True
                self._identify_pending = True
                self._identify_frames = []
                self.status.emit("Auto-identifying the table…")
                return
            prof = self.profile_store.get(profile_id)
            if prof is None:
                self.failed.emit(f"Profile '{profile_id}' not found")
                return
        self._apply_profile(prof, frame_size, 1.0, "selected by hand")

    def _apply_profile(self, prof: Profile, frame_size: Optional[tuple],
                       conf: float, why: str) -> None:
        with self.lock:
            self.active_profile = prof
            self.cfg.profiles.active = prof.id
            if frame_size:
                prof.detect.apply(self.cfg.detect, frame_size[0], frame_size[1])
            self.store = prof.load_templates()
            self.detector.store = self.store
            self.detector.cfg = self.cfg.detect
            self.tracker.reset_round()
        self.profile_changed.emit(prof, conf, why)
        self.status.emit(
            f"Table: {prof.describe()} — {self.store.total} templates, {why}")
        if frame_size:
            warning = prof.detect.size_warning(frame_size[1])
            if warning:
                self.failed.emit(warning)

    def capture_fingerprint(self, frames: Optional[List] = None):
        """Fingerprint the current view (used by the trainer when saving)."""
        if frames:
            return fp.compute(frames)
        try:
            return fp.compute([self.capture.grab()])
        except Exception:
            return None

    def _run_identification(self, frames: List) -> None:
        if not frames:
            return
        probe = fp.compute(frames)
        self.last_fingerprint = probe
        h, w = frames[-1].shape[:2]

        prof, dist, conf = self.profile_store.identify(probe)
        if prof is not None:
            if conf >= 0.5 and self.cfg.profiles.auto_apply_confident:
                self._apply_profile(prof, (w, h), conf,
                                    f"auto-detected ({conf*100:.0f}% match)")
                return
            self.profile_changed.emit(prof, conf, "possible match — confirm in Setup")
            return

        # Nothing local: ask the registry before giving up.
        if self.registry.enabled:
            self.status.emit("Unknown table — checking the profile registry…")
            hit = self.registry.match_index(probe)
            if hit is not None:
                entry, rdist = hit
                downloaded = self.registry.download(entry, self.profile_store)
                if downloaded is not None:
                    self._apply_profile(downloaded, (w, h), fp.confidence(rdist),
                                        "downloaded from the registry")
                    return

        if (self.fallback_profile is not None
                and (self.active_profile is None
                     or self.active_profile.id != self.fallback_profile.id)):
            self._apply_profile(self.fallback_profile, (w, h), 0.0,
                                "unknown table — using the built-in generic set")
            return
        self.profile_changed.emit(self.active_profile, 0.0,
                                  "unknown table — using the built-in generic set")

    # -- shoe operations (safe to call from the UI thread) -------------

    def _emit_snapshot(self) -> None:
        self.snapshot_ready.emit(self.shoe.snapshot())

    def add_card_manual(self, rank: str, is_red: Optional[bool] = None) -> None:
        with self.lock:
            self.shoe.add_card(rank, is_red)
        self._emit_snapshot()

    def undo_card(self) -> Optional[str]:
        with self.lock:
            rank = self.shoe.undo()
        self._emit_snapshot()
        return rank

    def reset_shoe(self) -> None:
        with self.lock:
            self.shoe.reset()
            self.tracker.reset_all()
            self.book.reset()
            self.gate.force()
        self.status.emit("New shoe — count reset")
        self._emit_snapshot()

    def new_round(self) -> None:
        with self.lock:
            # The user is asserting a new round, so drop the memory entirely:
            # whatever is on screen next should be counted as fresh cards.
            self.tracker.reset_round(remember=False)
            self.book.end_round()
            self.gate.force()
        self.status.emit("Round cleared — table positions freed")

    def set_decks(self, decks: float) -> None:
        with self.lock:
            self.cfg.game.decks = float(decks)
            self.shoe.set_decks(decks)
        self._emit_snapshot()

    def apply_ramp(self) -> None:
        g = self.cfg.game
        with self.lock:
            self.shoe.ramp = BetRamp(
                unit_size=g.unit_size, min_units=g.min_units, max_units=g.max_units,
                spread_start_tc=g.spread_start_tc, units_per_tc=g.units_per_tc,
                wong_out_below=g.wong_out_below,
            )
            self.shoe.base_edge_pct = g.base_edge_pct
            self.shoe.edge_per_tc_pct = g.edge_per_tc_pct
            self.shoe.true_count_rounding = g.true_count_rounding
        self._emit_snapshot()

    def snapshot(self) -> CountSnapshot:
        with self.lock:
            return self.shoe.snapshot()

    # -- worker loop ---------------------------------------------------

    def run(self) -> None:
        self._running = True
        self.status.emit("Watching")
        last_stats = time.time()
        frame_times: List[float] = []

        while self._running and not self.isInterruptionRequested():
            target_dt = 1.0 / max(0.5, self.cfg.capture.fps)
            loop_start = time.time()

            if self._rebuild_capture.is_set():
                self._rebuild_capture.clear()
                try:
                    self.capture.close()
                except Exception:
                    pass
                self.capture = self._make_capture()

            if self._reconfigure.is_set():
                self._reconfigure.clear()
                try:
                    if self.using_camera:
                        self.capture.configure(index=self.cfg.capture.camera_index)
                    else:
                        self.capture.configure(
                            monitor=self.cfg.capture.monitor,
                            region=self.cfg.capture.region,
                            clear_region=self.cfg.capture.region is None,
                        )
                except Exception as exc:
                    self.failed.emit(f"Capture reconfigure failed: {exc}")

            if self._paused:
                self.msleep(120)
                continue

            try:
                frame = self.capture.grab()
            except Exception as exc:
                self.failed.emit(
                    (f"Camera capture failed: {exc}" if self.using_camera
                     else f"Screen capture failed: {exc}"))
                self.msleep(1000)
                continue

            scale = self.cfg.capture.downscale
            if scale and scale > 1.01:
                import cv2
                frame = cv2.resize(frame, None, fx=1.0 / scale, fy=1.0 / scale,
                                   interpolation=cv2.INTER_AREA)
            # Only meaningful for a screen grab -- the exclusion rectangles are
            # desktop coordinates, and a webcam cannot see this app's windows.
            if not self.using_camera:
                frame = self._mask_own_windows(frame)

            # -- Gemini path: ask what is on the table, diff against last time
            if self.using_gemini:
                try:
                    self._gemini_tick(frame, last_stats)
                except Exception as exc:
                    self.failed.emit(f"Screen reading error: {exc}")
                    self.msleep(500)
                now = time.time()
                if now - last_stats > 0.5:
                    last_stats = now
                    self.stats_ready.emit(self.stats)
                slack = target_dt - (time.time() - loop_start)
                if slack > 0:
                    self.msleep(int(slack * 1000))
                continue

            # -- table identification, spread over consecutive frames. A real
            # table has no interface to fingerprint, so this is screen-only.
            if self._identify_pending and not self.using_camera:
                self._identify_countdown -= 1
                if self._identify_countdown <= 0:
                    self._identify_frames.append(frame)
                    self._identify_countdown = 2   # sample every 3rd frame
                    wanted = max(1, self.cfg.profiles.identify_frames)
                    if len(self._identify_frames) >= wanted:
                        buffered = self._identify_frames
                        self._identify_frames = []
                        self._identify_pending = False
                        try:
                            self._run_identification(buffered)
                        except Exception as exc:
                            self.failed.emit(f"Table identification failed: {exc}")

            # A frame caught mid-deal is smeared past reading. Skipping it
            # costs one frame; reading it risks banking the round early on a
            # table that only *looks* like it lost cards. Only filmed tables
            # have the problem -- drawn card art is never out of focus.
            if self.watching_filmed_table and not self.quality.accept(frame):
                slack = target_dt - (time.time() - loop_start)
                if slack > 0:
                    self.msleep(int(slack * 1000))
                continue

            with self.lock:
                empty_templates = self.store.is_empty
            if empty_templates:
                self.status.emit(
                    "No card templates for this table — see Setup → Table profile")
                # Still report, otherwise the interface sits on a stale
                # "waiting for the first frame" and never says what is wrong.
                now = time.time()
                if now - last_stats > 0.5:
                    last_stats = now
                    self.stats = EngineStats(
                        fps=0.0, templates=0,
                        identified=self.active_profile is not None)
                    self.stats_ready.emit(self.stats)
                self.msleep(700)
                continue

            try:
                with self.lock:
                    # Real cards arrive as quadrilaterals in perspective, so
                    # they need finding differently -- but once read they are
                    # ranks in positions like any others, and everything from
                    # grouping onwards is shared.
                    detect = self._detect_cfg()
                    if self.using_camera:
                        result = irl.scan(frame, self.store, detect)
                    else:
                        result = scan_zoomed(frame, self.store, detect,
                                             self._reading_zoom(frame))
                    state = group_into_hands(result.cards)
                    delta = self.book.update(state)
                    for was, now in delta.corrected:
                        self.shoe.remove_card(was)
                        self.shoe.add_card(now)
                    for rank in delta.added:
                        self.shoe.add_card(rank)
                    snap = self.shoe.snapshot()
                    rounds = self.book.rounds
                self.last_table_state = state
            except Exception as exc:
                self.failed.emit(f"Detection error: {exc}")
                self.msleep(500)
                continue

            if delta.added:
                self.cards_counted.emit(
                    [CardEvent(rank=r, is_red=None, x=0, y=0, score=1.0)
                     for r in delta.added])
            if delta.corrected:
                fixes = ", ".join(f"{a}->{b}" for a, b in delta.corrected)
                self.status.emit(f"Corrected an earlier reading: {fixes}")
            self.snapshot_ready.emit(snap)
            self.table_read.emit(state)

            if self._want_debug:
                self.debug_frame.emit(
                    irl.annotate(frame, result) if self.using_camera
                    else annotate_cards(frame, result.cards, state))

            now = time.time()
            frame_times.append(now)
            frame_times = [tstamp for tstamp in frame_times if now - tstamp < 3.0]
            if now - last_stats > 0.5:
                last_stats = now
                self.stats = EngineStats(
                    fps=len(frame_times) / 3.0,
                    detect_ms=result.elapsed_ms,
                    detections=len([c for c in result.cards if c.rank]),
                    candidates=result.surfaces,
                    rounds=rounds,
                    templates=self.store.total,
                    identified=self.active_profile is not None,
                    mode="camera" if self.using_camera else "cards",
                    table=state.describe(),
                )
                self.stats_ready.emit(self.stats)

            slack = target_dt - (time.time() - loop_start)
            if slack > 0:
                self.msleep(int(slack * 1000))

        self.capture.close()
        self.status.emit("Stopped")
