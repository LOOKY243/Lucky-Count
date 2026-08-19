"""Main application window."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QSizePolicy, QSpinBox,
    QSplitter, QStatusBar, QTabWidget, QTableWidget, QTableWidgetItem, QTextEdit,
    QVBoxLayout, QWidget,
)

from counter.camera import describe_cameras, list_cameras
from counter.capture import describe_monitors
from counter.config import AppConfig
from counter.counting import RANKS, SYSTEM_NAME, CountSnapshot
from counter.engine import CountEngine, EngineStats
from counter.profiles import Profile
from counter.strategy import Rules, advise, deviation_watchlist, hand_value
from counter.templates import TemplateStore
from counter.tracker import CardEvent

from .overlay import Overlay, count_colour
from .trainer import TrainerDialog, bgr_to_pixmap

DECK_PRESETS = [1.0, 2.0, 4.0, 5.0, 6.0, 8.0]

STYLE = """
QMainWindow, QDialog { background: #0f1319; }
QWidget { color: #dbe3ec; font-size: 13px; }
QGroupBox {
    border: 1px solid #232b36; border-radius: 8px;
    margin-top: 14px; padding-top: 10px; font-weight: 600;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; color: #8ea0b6; }
QPushButton {
    background: #1b2330; border: 1px solid #2c3644; border-radius: 6px;
    padding: 6px 12px;
}
QPushButton:hover { background: #243040; border-color: #3d4a5c; }
QPushButton:pressed { background: #16202c; }
QPushButton:disabled { color: #5a6675; border-color: #232b36; }
QPushButton#primary { background: #166534; border-color: #22c55e; color: #eafff1; }
QPushButton#primary:hover { background: #1a7a3f; }
QPushButton#danger { background: #4c1d24; border-color: #b91c3c; }
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QTextEdit {
    background: #151b24; border: 1px solid #2c3644; border-radius: 6px; padding: 4px 6px;
}
QComboBox::drop-down { border: none; }
QTabWidget::pane { border: 1px solid #232b36; border-radius: 8px; top: -1px; }
QTabBar::tab {
    background: #141a22; padding: 8px 18px; border: 1px solid #232b36;
    border-bottom: none; border-top-left-radius: 7px; border-top-right-radius: 7px;
    color: #8ea0b6;
}
QTabBar::tab:selected { background: #1b232e; color: #e6edf5; }
QTableWidget {
    background: #121820; gridline-color: #232b36; border: 1px solid #232b36;
    border-radius: 6px;
}
QHeaderView::section {
    background: #182029; color: #8ea0b6; border: none; padding: 5px;
    border-right: 1px solid #232b36;
}
QProgressBar {
    background: #182029; border: none; border-radius: 4px; height: 10px; text-align: center;
}
QProgressBar::chunk { background: #38bdf8; border-radius: 4px; }
QLabel#caption { color: #7c8aa0; font-size: 10px; letter-spacing: 1.5px; }
QFrame#card { background: #141b24; border: 1px solid #232b36; border-radius: 10px; }
"""


class StatTile(QFrame):
    """A caption + big value block."""

    def __init__(self, caption: str, size: int = 30, mono: bool = True) -> None:
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 12)
        layout.setSpacing(2)
        cap = QLabel(caption.upper())
        cap.setObjectName("caption")
        self.value = QLabel("—")
        font = QFont("Consolas" if mono else "", size)
        font.setBold(True)
        self.value.setFont(font)
        self.sub = QLabel("")
        self.sub.setStyleSheet("color:#6b7a8d; font-size:11px;")
        layout.addWidget(cap)
        layout.addWidget(self.value)
        layout.addWidget(self.sub)

    def set(self, text: str, colour: Optional[str] = None, sub: str = "") -> None:
        self.value.setText(text)
        if colour:
            self.value.setStyleSheet(f"color:{colour};")
        self.sub.setText(sub)


class MainWindow(QMainWindow):
    def __init__(self, cfg: AppConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.setWindowTitle("Blackjack Card Counter")
        self.resize(1120, 780)
        self.setStyleSheet(STYLE)

        self.engine = CountEngine(cfg)
        self.overlay: Optional[Overlay] = None
        self.card_log: List[tuple] = []
        self._live_state = None
        self._last_snapshot: Optional[CountSnapshot] = None

        self._build_ui()
        self._wire_engine()
        self._install_shortcuts()
        self._refresh_template_status()
        self.engine.start()

        if cfg.ui.overlay_enabled:
            self._toggle_overlay(True)

        # Push an initial snapshot so the tiles are not blank on launch.
        QTimer.singleShot(80, lambda: self._on_snapshot(self.engine.snapshot()))

    # ================================================================ UI

    def _build_ui(self) -> None:
        # Probed lazily: opening every camera index takes seconds and most
        # sessions never leave screen capture. None means "not looked yet".
        self._cameras: Optional[List[dict]] = None
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 8)
        root.addLayout(self._build_toolbar())

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_count_tab(), "Count")
        self.tabs.addTab(self._build_setup_tab(), "Setup")
        self.tabs.addTab(self._build_strategy_tab(), "Strategy")
        self.tabs.addTab(self._build_log_tab(), "Log")
        root.addWidget(self.tabs, 1)

        self.setStatusBar(QStatusBar())
        self.perf_label = QLabel("")
        self.perf_label.setStyleSheet("color:#6b7a8d;")
        self.statusBar().addPermanentWidget(self.perf_label)
        self.statusBar().showMessage("Starting…")

    # -- toolbar -------------------------------------------------------

    def _build_toolbar(self) -> QHBoxLayout:
        bar = QHBoxLayout()

        self.watch_btn = QPushButton("Pause watching")
        self.watch_btn.setObjectName("primary")
        self.watch_btn.clicked.connect(self._toggle_watch)
        bar.addWidget(self.watch_btn)

        bar.addSpacing(10)
        bar.addWidget(QLabel("Decks:"))
        self.deck_combo = QComboBox()
        for d in DECK_PRESETS:
            self.deck_combo.addItem(f"{d:g}", d)
        self.deck_combo.addItem("Custom…", None)
        idx = self.deck_combo.findData(self.cfg.game.decks)
        self.deck_combo.setCurrentIndex(idx if idx >= 0 else self.deck_combo.count() - 1)
        self.deck_combo.currentIndexChanged.connect(self._on_deck_combo)
        bar.addWidget(self.deck_combo)

        self.deck_spin = QDoubleSpinBox()
        self.deck_spin.setRange(0.5, 12.0)
        self.deck_spin.setSingleStep(0.5)
        self.deck_spin.setDecimals(1)
        self.deck_spin.setValue(self.cfg.game.decks)
        self.deck_spin.setVisible(idx < 0)
        self.deck_spin.valueChanged.connect(self._on_deck_spin)
        bar.addWidget(self.deck_spin)

        bar.addSpacing(10)
        system_label = QLabel(f"System: <b>{SYSTEM_NAME}</b>")
        system_label.setToolTip("2-6 count +1, 7-9 count 0, 10 through Ace count -1.")
        bar.addWidget(system_label)

        bar.addSpacing(10)
        # Which reader is running decides whether the count can be trusted, so
        # it belongs in front of you, not three clicks away in Setup.
        self.mode_badge = QLabel()
        self.mode_badge.setToolTip("Click Setup → Screen reading to change this.")
        bar.addWidget(self.mode_badge)

        bar.addStretch(1)

        self.table_label = QLabel("Identifying table…")
        self.table_label.setStyleSheet("color:#8ea0b6;")
        self.table_label.setToolTip("Which table profile is driving recognition.")
        bar.addWidget(self.table_label)
        bar.addSpacing(10)

        self.overlay_check = QCheckBox("Overlay HUD")
        self.overlay_check.setChecked(self.cfg.ui.overlay_enabled)
        self.overlay_check.toggled.connect(self._toggle_overlay)
        bar.addWidget(self.overlay_check)

        # Kept in the toolbar rather than on a tab: when nothing is being
        # counted, this is the one control the user needs to find immediately.
        self.diag_btn = QPushButton("Why isn't it counting?")
        self.diag_btn.setToolTip(
            "Grab a frame and walk the whole pipeline, reporting the exact "
            "stage that fails and what to do about it.")
        self.diag_btn.clicked.connect(self._run_diagnosis)
        bar.addWidget(self.diag_btn)

        train_btn = QPushButton("Train templates…")
        train_btn.clicked.connect(self._open_trainer)
        bar.addWidget(train_btn)
        return bar

    def _set_diag_alert(self, alert: bool) -> None:
        """Make the diagnose button loud while nothing is being recognised."""
        if getattr(self, "_diag_alert", None) == alert:
            return
        self._diag_alert = alert
        self.diag_btn.setStyleSheet(
            "background:#7f1d1d; border:1px solid #ef4444; color:#fee2e2;"
            "font-weight:600;" if alert else "")
        self.diag_btn.setText("⚠  Why isn't it counting?" if alert
                              else "Why isn't it counting?")

    # -- count tab -----------------------------------------------------

    def _build_count_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        tiles = QHBoxLayout()
        self.tile_tc = StatTile("True count", 42)
        self.tile_rc = StatTile("Running count", 34)
        self.tile_bet = StatTile("Bet", 34)
        self.tile_decks = StatTile("Decks left", 34)
        self.tile_edge = StatTile("Your edge", 30)
        for t in (self.tile_tc, self.tile_rc, self.tile_bet, self.tile_decks, self.tile_edge):
            tiles.addWidget(t)
        layout.addLayout(tiles)

        # -- what to do with the hand on the table right now
        move_box = QGroupBox("Best move")
        move_layout = QHBoxLayout(move_box)
        self.tile_move = StatTile("Play this hand", 40, mono=False)
        self.tile_move.setMinimumWidth(300)
        move_layout.addWidget(self.tile_move)

        detail = QVBoxLayout()
        self.move_hand = QLabel("—")
        f = QFont("Consolas", 15)
        f.setBold(True)
        self.move_hand.setFont(f)
        detail.addWidget(self.move_hand)
        self.move_why = QLabel("Waiting for a hand.")
        self.move_why.setWordWrap(True)
        self.move_why.setStyleSheet("color:#8ea0b6;")
        detail.addWidget(self.move_why)
        detail.addStretch(1)
        move_layout.addLayout(detail, 1)
        layout.addWidget(move_box)

        # -- shoe progress
        shoe_box = QGroupBox("Shoe")
        shoe_layout = QVBoxLayout(shoe_box)
        self.pen_bar = QProgressBar()
        self.pen_bar.setRange(0, 100)
        self.pen_bar.setFormat("%p% dealt")
        self.pen_bar.setTextVisible(True)
        shoe_layout.addWidget(self.pen_bar)
        self.shoe_label = QLabel("—")
        self.shoe_label.setStyleSheet("color:#8ea0b6;")
        shoe_layout.addWidget(self.shoe_label)

        controls = QHBoxLayout()
        for text, slot, obj in (
            ("New shoe  (Ctrl+R)", self._new_shoe, "danger"),
            ("New round  (Ctrl+N)", self.engine.new_round, ""),
            ("Undo card  (Ctrl+Z)", self._undo, ""),
        ):
            btn = QPushButton(text)
            btn.clicked.connect(slot)
            if obj:
                btn.setObjectName(obj)
            controls.addWidget(btn)
        controls.addStretch(1)
        shoe_layout.addLayout(controls)
        layout.addWidget(shoe_box)

        lower = QSplitter(Qt.Orientation.Horizontal)

        # -- manual entry
        manual_box = QGroupBox("Add a card by hand (if one was missed)")
        manual_grid = QGridLayout(manual_box)
        for i, rank in enumerate(RANKS):
            btn = QPushButton(rank)
            btn.setFixedHeight(38)
            btn.clicked.connect(lambda _c=False, r=rank: self.engine.add_card_manual(r))
            manual_grid.addWidget(btn, i // 7, i % 7)
        lower.addWidget(manual_box)

        # -- remaining composition
        comp_box = QGroupBox("Cards remaining")
        comp_layout = QVBoxLayout(comp_box)
        self.comp_table = QTableWidget(2, len(RANKS))
        self.comp_table.setVerticalHeaderLabels(["Seen", "Left"])
        self.comp_table.setHorizontalHeaderLabels(RANKS)
        self.comp_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.comp_table.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.comp_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.comp_table.setFixedHeight(96)
        comp_layout.addWidget(self.comp_table)

        self.ace_label = QLabel("—")
        self.ace_label.setStyleSheet("color:#8ea0b6;")
        comp_layout.addWidget(self.ace_label)
        comp_layout.addStretch(1)
        lower.addWidget(comp_box)
        lower.setSizes([420, 660])
        layout.addWidget(lower, 1)

        banner_row = QHBoxLayout()
        self.template_banner = QLabel()
        self.template_banner.setWordWrap(True)
        self.template_banner.setStyleSheet(
            "background:#2a2313; border:1px solid #a16207; border-radius:6px; padding:8px;")
        banner_row.addWidget(self.template_banner, 1)
        layout.addLayout(banner_row)

        self.pipeline_label = QLabel("waiting for the first frame…")
        self.pipeline_label.setStyleSheet("color:#6b7a8d;")
        layout.addWidget(self.pipeline_label)
        return page

    # -- setup tab -----------------------------------------------------

    def _build_setup_tab(self) -> QWidget:
        page = QWidget()
        outer = QHBoxLayout(page)

        left = QVBoxLayout()

        read_box = QGroupBox("Screen reading")
        read_form = QFormLayout(read_box)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Local — card detection (fast, free)", "templates")
        self.mode_combo.addItem("Gemini (needs an API key)", "gemini")
        idx = self.mode_combo.findData(self.cfg.reader.mode)
        self.mode_combo.setCurrentIndex(max(0, idx))
        self.mode_combo.currentIndexChanged.connect(self._on_reader_mode)
        read_form.addRow("Mode", self.mode_combo)

        self.api_key_edit = QLineEdit(self.cfg.reader.api_key)
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("paste a Gemini API key, or set GEMINI_API_KEY")
        self.api_key_edit.editingFinished.connect(self._apply_reader_settings)
        read_form.addRow("API key", self.api_key_edit)

        self.model_edit = QLineEdit(self.cfg.reader.model)
        self.model_edit.setToolTip("Model id. Flash-class models are fast and cheap "
                                   "enough for this; change it if the name moves.")
        self.model_edit.editingFinished.connect(self._apply_reader_settings)
        read_form.addRow("Model", self.model_edit)

        self.read_status = QLabel("—")
        self.read_status.setWordWrap(True)
        self.read_status.setStyleSheet("color:#8ea0b6;")
        read_form.addRow("Last read", self.read_status)

        read_btns = QHBoxLayout()
        read_now = QPushButton("Read now")
        read_now.setToolTip("Take a reading immediately rather than waiting for "
                            "the picture to change.")
        read_now.clicked.connect(self.engine.read_now)
        read_btns.addWidget(read_now)
        read_btns.addStretch(1)
        read_form.addRow(self._wrap(read_btns))
        left.addWidget(read_box)

        prof_box = QGroupBox("Table profile")
        prof_layout = QVBoxLayout(prof_box)
        self.profile_status = QLabel("Identifying…")
        self.profile_status.setWordWrap(True)
        prof_layout.addWidget(self.profile_status)

        prof_row = QHBoxLayout()
        self.profile_combo = QComboBox()
        self.profile_combo.setToolTip(
            "Auto-detect fingerprints the table and picks the matching profile.\n"
            "Override it here if the wrong one is chosen.")
        self.profile_combo.currentIndexChanged.connect(self._on_profile_selected)
        prof_row.addWidget(self.profile_combo, 1)
        ident_btn = QPushButton("Identify now")
        ident_btn.clicked.connect(self._identify_now)
        prof_row.addWidget(ident_btn)
        prof_layout.addLayout(prof_row)

        prof_btns = QHBoxLayout()
        for text, slot in (("Export…", self._export_profile),
                           ("Import…", self._import_profile),
                           ("Delete", self._delete_profile)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            prof_btns.addWidget(b)
        prof_btns.addStretch(1)
        prof_layout.addLayout(prof_btns)

        reg_row = QHBoxLayout()
        reg_row.addWidget(QLabel("Registry:"))
        self.registry_edit = QLineEdit(self.cfg.profiles.registry_url)
        self.registry_edit.setPlaceholderText(
            "https://… (leave blank to use local profiles only)")
        self.registry_edit.editingFinished.connect(self._on_registry_changed)
        reg_row.addWidget(self.registry_edit, 1)
        prof_layout.addLayout(reg_row)
        left.addWidget(prof_box)

        cap_box = QGroupBox("What to watch")
        cap_form = QFormLayout(cap_box)

        self.source_combo = QComboBox()
        self.source_combo.addItem("This screen — online table", "screen")
        self.source_combo.addItem("Camera — real cards in front of me", "camera")
        self.source_combo.setCurrentIndex(1 if self.cfg.capture.is_camera else 0)
        self.source_combo.currentIndexChanged.connect(self._on_source)
        cap_form.addRow("Source", self.source_combo)

        self.kind_combo = QComboBox()
        self.kind_combo.addItem("Live dealer — real cards, filmed", "live")
        self.kind_combo.addItem("Electronic / RNG — drawn card art", "digital")
        self.kind_combo.setCurrentIndex(0 if self.cfg.game.is_filmed else 1)
        self.kind_combo.setToolTip(
            "Live-dealer tables deal from a real shoe, so the count means "
            "something.\nElectronic blackjack reshuffles every hand — nothing "
            "carries over, and no count can help.")
        self.kind_combo.currentIndexChanged.connect(self._on_table_kind)
        cap_form.addRow("Table", self.kind_combo)

        cam_row = QHBoxLayout()
        self.camera_combo = QComboBox()
        self.camera_combo.setToolTip("Which camera to read the table through.")
        self.camera_combo.currentIndexChanged.connect(self._on_camera)
        rescan_btn = QPushButton("Rescan")
        rescan_btn.setToolTip("Look for cameras again, after plugging one in.")
        rescan_btn.clicked.connect(lambda: self._refresh_cameras(force=True))
        cam_row.addWidget(self.camera_combo, 1)
        cam_row.addWidget(rescan_btn)
        self.camera_row = self._wrap(cam_row)
        cap_form.addRow("Camera", self.camera_row)

        self.monitor_combo = QComboBox()
        monitors = describe_monitors()
        self.monitor_combo.addItems(monitors or ["(no monitors found)"])
        if 0 <= self.cfg.capture.monitor < self.monitor_combo.count():
            self.monitor_combo.setCurrentIndex(self.cfg.capture.monitor)
        self.monitor_combo.currentIndexChanged.connect(self._on_monitor)
        cap_form.addRow("Monitor", self.monitor_combo)

        region_row = QHBoxLayout()
        self.region_label = QLabel(self._region_text())
        pick_btn = QPushButton("Select region…")
        pick_btn.clicked.connect(self._pick_region)
        clear_btn = QPushButton("Use whole monitor")
        clear_btn.clicked.connect(self._clear_region)
        region_row.addWidget(self.region_label, 1)
        region_row.addWidget(pick_btn)
        region_row.addWidget(clear_btn)
        self.region_row = self._wrap(region_row)
        cap_form.addRow("Region", self.region_row)

        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(0.5, 30.0)
        self.fps_spin.setSingleStep(0.5)
        self.fps_spin.setValue(self.cfg.capture.fps)
        self.fps_spin.valueChanged.connect(
            lambda v: setattr(self.cfg.capture, "fps", float(v)))
        cap_form.addRow("Frames / second", self.fps_spin)

        self.downscale_spin = QDoubleSpinBox()
        self.downscale_spin.setRange(1.0, 4.0)
        self.downscale_spin.setSingleStep(0.25)
        self.downscale_spin.setValue(self.cfg.capture.downscale)
        self.downscale_spin.setToolTip(
            "Shrink the frame before detection. Faster, but small glyphs may drop out.")
        self.downscale_spin.valueChanged.connect(
            lambda v: setattr(self.cfg.capture, "downscale", float(v)))
        cap_form.addRow("Downscale", self.downscale_spin)
        self.capture_form = cap_form
        self._apply_source_visibility()
        if self.cfg.capture.is_camera:
            self._refresh_cameras()
        left.addWidget(cap_box)

        det_box = QGroupBox("Recognition")
        det_form = QFormLayout(det_box)
        self.method_combo = QComboBox()
        self.method_combo.addItems(["components", "sweep"])
        self.method_combo.setToolTip(
            "components: fast and scale-invariant (recommended).\n"
            "sweep: slower template sliding, better for broken glyphs.")
        self.method_combo.currentTextChanged.connect(self.engine.set_method)
        det_form.addRow("Method", self.method_combo)

        self.thresh_spin = QDoubleSpinBox()
        self.thresh_spin.setRange(0.30, 0.99)
        self.thresh_spin.setSingleStep(0.02)
        self.thresh_spin.setValue(self.cfg.detect.match_threshold)
        self.thresh_spin.valueChanged.connect(
            lambda v: setattr(self.cfg.detect, "match_threshold", float(v)))
        det_form.addRow("Match threshold", self.thresh_spin)

        self.block_spin = QSpinBox()
        self.block_spin.setRange(3, 151)
        self.block_spin.setSingleStep(2)
        self.block_spin.setValue(self.cfg.detect.ink_block_size)
        self.block_spin.valueChanged.connect(
            lambda v: setattr(self.cfg.detect, "ink_block_size", int(v) | 1))
        det_form.addRow("Ink window", self.block_spin)

        self.offset_spin = QSpinBox()
        self.offset_spin.setRange(-40, 60)
        self.offset_spin.setValue(self.cfg.detect.ink_offset)
        self.offset_spin.valueChanged.connect(
            lambda v: setattr(self.cfg.detect, "ink_offset", int(v)))
        det_form.addRow("Ink bias", self.offset_spin)

        self.bright_spin = QSpinBox()
        self.bright_spin.setRange(0, 254)
        self.bright_spin.setValue(self.cfg.detect.min_card_brightness)
        self.bright_spin.valueChanged.connect(
            lambda v: setattr(self.cfg.detect, "min_card_brightness", int(v)))
        det_form.addRow("Card brightness", self.bright_spin)

        glyph_row = QHBoxLayout()
        self.glyph_min_spin = QSpinBox()
        self.glyph_min_spin.setRange(5, 200)
        self.glyph_min_spin.setValue(self.cfg.detect.glyph_min_h)
        self.glyph_max_spin = QSpinBox()
        self.glyph_max_spin.setRange(6, 300)
        self.glyph_max_spin.setValue(self.cfg.detect.glyph_max_h)
        for w, attr in ((self.glyph_min_spin, "glyph_min_h"),
                        (self.glyph_max_spin, "glyph_max_h")):
            w.valueChanged.connect(lambda v, a=attr: setattr(self.cfg.detect, a, int(v)))
        auto_btn = QPushButton("Match my templates")
        auto_btn.setToolTip(
            "Narrow the height window to the size your templates were captured at.\n"
            "This is the most effective way to stop chip values and other bright UI\n"
            "text being counted as cards — at the cost of scale invariance, so redo\n"
            "it if you resize the game window.")
        auto_btn.clicked.connect(self._auto_glyph_height)
        glyph_row.addWidget(self.glyph_min_spin)
        glyph_row.addWidget(QLabel("to"))
        glyph_row.addWidget(self.glyph_max_spin)
        glyph_row.addWidget(auto_btn)
        det_form.addRow("Rank glyph height (px)", self._wrap(glyph_row))

        self.colour_check = QCheckBox("Sample glyph colour (needed by Red 7)")
        self.colour_check.setChecked(self.cfg.detect.use_colour)
        self.colour_check.toggled.connect(
            lambda v: setattr(self.cfg.detect, "use_colour", bool(v)))
        det_form.addRow("", self.colour_check)
        left.addWidget(det_box)

        trk_box = QGroupBox("Counting each card once")
        trk_form = QFormLayout(trk_box)
        self.hits_spin = QSpinBox()
        self.hits_spin.setRange(1, 15)
        self.hits_spin.setValue(self.cfg.track.min_hits)
        self.hits_spin.setToolTip("Frames a card must be seen before it is counted.")
        self.hits_spin.valueChanged.connect(
            lambda v: setattr(self.cfg.track, "min_hits", int(v)))
        trk_form.addRow("Confirm frames", self.hits_spin)

        self.radius_spin = QSpinBox()
        self.radius_spin.setRange(4, 200)
        self.radius_spin.setValue(self.cfg.track.match_radius)
        self.radius_spin.valueChanged.connect(
            lambda v: setattr(self.cfg.track, "match_radius", int(v)))
        trk_form.addRow("Match radius (px)", self.radius_spin)

        self.empty_spin = QSpinBox()
        self.empty_spin.setRange(1, 60)
        self.empty_spin.setValue(self.cfg.track.empty_frames_to_reset_round)
        self.empty_spin.setToolTip(
            "Empty frames before the table is considered cleared for a new round.")
        self.empty_spin.valueChanged.connect(
            lambda v: setattr(self.cfg.track, "empty_frames_to_reset_round", int(v)))
        trk_form.addRow("Clear-table frames", self.empty_spin)
        left.addWidget(trk_box)
        left.addStretch(1)
        outer.addLayout(left, 1)

        right = QVBoxLayout()

        bet_box = QGroupBox("Bankroll & bet ramp")
        bet_form = QFormLayout(bet_box)
        self.unit_spin = QDoubleSpinBox()
        self.unit_spin.setRange(0.5, 100000.0)
        self.unit_spin.setDecimals(2)
        self.unit_spin.setValue(self.cfg.game.unit_size)
        self.max_units_spin = QSpinBox()
        self.max_units_spin.setRange(1, 200)
        self.max_units_spin.setValue(self.cfg.game.max_units)
        self.per_tc_spin = QDoubleSpinBox()
        self.per_tc_spin.setRange(0.0, 20.0)
        self.per_tc_spin.setSingleStep(0.5)
        self.per_tc_spin.setValue(self.cfg.game.units_per_tc)
        self.start_tc_spin = QDoubleSpinBox()
        self.start_tc_spin.setRange(-5.0, 10.0)
        self.start_tc_spin.setSingleStep(0.5)
        self.start_tc_spin.setValue(self.cfg.game.spread_start_tc)
        self.wong_spin = QDoubleSpinBox()
        self.wong_spin.setRange(-10.0, 10.0)
        self.wong_spin.setSingleStep(0.5)
        self.wong_spin.setSpecialValueText("never")
        self.wong_spin.setValue(self.cfg.game.wong_out_below
                                if self.cfg.game.wong_out_below is not None else -10.0)
        for w in (self.unit_spin, self.max_units_spin, self.per_tc_spin,
                  self.start_tc_spin, self.wong_spin):
            w.valueChanged.connect(self._apply_bet_settings)
        bet_form.addRow("Unit size", self.unit_spin)
        bet_form.addRow("Max units", self.max_units_spin)
        bet_form.addRow("Units per +1 TC", self.per_tc_spin)
        bet_form.addRow("Spread starts at TC", self.start_tc_spin)
        bet_form.addRow("Sit out below TC", self.wong_spin)

        self.ramp_table = QTableWidget(0, 3)
        self.ramp_table.setHorizontalHeaderLabels(["True count", "Units", "Bet"])
        self.ramp_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.ramp_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.ramp_table.setFixedHeight(200)
        bet_form.addRow(self.ramp_table)
        right.addWidget(bet_box)

        rules_box = QGroupBox("Table rules")
        rules_form = QFormLayout(rules_box)
        self.h17_check = QCheckBox("Dealer hits soft 17")
        self.h17_check.setChecked(self.cfg.game.dealer_hits_soft_17)
        self.das_check = QCheckBox("Double after split allowed")
        self.das_check.setChecked(self.cfg.game.double_after_split)
        self.surr_check = QCheckBox("Late surrender allowed")
        self.surr_check.setChecked(self.cfg.game.surrender_allowed)
        for c, attr in ((self.h17_check, "dealer_hits_soft_17"),
                        (self.das_check, "double_after_split"),
                        (self.surr_check, "surrender_allowed")):
            c.toggled.connect(lambda v, a=attr: setattr(self.cfg.game, a, bool(v)))
            c.toggled.connect(self._update_advice)
            rules_form.addRow(c)

        self.rounding_combo = QComboBox()
        self.rounding_combo.addItems(["quarter", "half", "floor", "exact"])
        self.rounding_combo.setCurrentText(self.cfg.game.true_count_rounding)
        self.rounding_combo.currentTextChanged.connect(self._apply_bet_settings)
        rules_form.addRow("True count rounding", self.rounding_combo)
        right.addWidget(rules_box)

        ov_box = QGroupBox("Overlay HUD")
        ov_form = QFormLayout(ov_box)
        self.opacity_spin = QDoubleSpinBox()
        self.opacity_spin.setRange(0.20, 1.00)
        self.opacity_spin.setSingleStep(0.05)
        self.opacity_spin.setValue(self.cfg.ui.overlay_opacity)
        self.opacity_spin.valueChanged.connect(self._apply_overlay_settings)
        ov_form.addRow("Opacity", self.opacity_spin)

        self.click_through_check = QCheckBox("Click through it (mouse passes to the game)")
        self.click_through_check.setToolTip(
            "Turn this off again if you need to drag the HUD somewhere else.")
        self.click_through_check.setChecked(self.cfg.ui.overlay_click_through)
        self.click_through_check.toggled.connect(self._apply_overlay_settings)
        ov_form.addRow("", self.click_through_check)
        right.addWidget(ov_box)

        dbg_box = QGroupBox("Live detection preview")
        dbg_layout = QVBoxLayout(dbg_box)
        self.debug_check = QCheckBox("Show what the detector sees")
        self.debug_check.setChecked(self.cfg.ui.show_debug_view)
        self.debug_check.toggled.connect(self._toggle_debug)
        dbg_layout.addWidget(self.debug_check)
        self.debug_view = QLabel("preview off")
        self.debug_view.setMinimumHeight(220)
        self.debug_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.debug_view.setStyleSheet(
            "background:#0b0e13; border:1px solid #232b36; border-radius:6px; color:#5a6675;")
        self.debug_view.setSizePolicy(QSizePolicy.Policy.Expanding,
                                      QSizePolicy.Policy.Expanding)
        dbg_layout.addWidget(self.debug_view, 1)
        right.addWidget(dbg_box, 1)

        outer.addLayout(right, 1)
        self._refresh_ramp_table()
        return page

    # -- strategy tab --------------------------------------------------

    def _build_strategy_tab(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)

        left = QVBoxLayout()
        hand_box = QGroupBox("Your hand")
        hand_layout = QVBoxLayout(hand_box)
        self.hand_display = QLabel("—")
        f = QFont("Consolas", 22)
        f.setBold(True)
        self.hand_display.setFont(f)
        hand_layout.addWidget(self.hand_display)

        add_grid = QGridLayout()
        for i, rank in enumerate(RANKS):
            btn = QPushButton(rank)
            btn.setFixedHeight(34)
            btn.clicked.connect(lambda _c=False, r=rank: self._add_hand_card(r))
            add_grid.addWidget(btn, i // 7, i % 7)
        hand_layout.addLayout(add_grid)

        hand_btns = QHBoxLayout()
        clear = QPushButton("Clear hand")
        clear.clicked.connect(self._clear_hand)
        back = QPushButton("Remove last")
        back.clicked.connect(self._pop_hand_card)
        hand_btns.addWidget(clear)
        hand_btns.addWidget(back)
        hand_btns.addStretch(1)
        hand_layout.addLayout(hand_btns)
        left.addWidget(hand_box)

        dealer_box = QGroupBox("Dealer upcard")
        dealer_layout = QGridLayout(dealer_box)
        self.dealer_up: Optional[str] = None
        self.dealer_buttons = {}
        for i, rank in enumerate(RANKS):
            btn = QPushButton(rank)
            btn.setCheckable(True)
            btn.setFixedHeight(34)
            btn.clicked.connect(lambda _c=False, r=rank: self._set_dealer(r))
            self.dealer_buttons[rank] = btn
            dealer_layout.addWidget(btn, i // 7, i % 7)
        left.addWidget(dealer_box)
        left.addStretch(1)
        layout.addLayout(left, 1)

        right = QVBoxLayout()
        self.advice_tile = StatTile("Play", 40, mono=False)
        right.addWidget(self.advice_tile)

        self.advice_detail = QLabel("Pick your cards and the dealer upcard.")
        self.advice_detail.setWordWrap(True)
        self.advice_detail.setStyleSheet(
            "background:#141b24; border:1px solid #232b36; border-radius:8px; padding:10px;")
        right.addWidget(self.advice_detail)

        dev_box = QGroupBox("Index plays live at this count")
        dev_layout = QVBoxLayout(dev_box)
        self.dev_list = QTextEdit()
        self.dev_list.setReadOnly(True)
        dev_layout.addWidget(self.dev_list)
        right.addWidget(dev_box, 1)
        layout.addLayout(right, 1)

        self.player_hand: List[str] = []
        return page

    # -- log tab -------------------------------------------------------

    def _build_log_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        self.log_table = QTableWidget(0, 5)
        self.log_table.setHorizontalHeaderLabels(
            ["Time", "Card", "Colour", "Running", "True"])
        self.log_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.log_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.log_table, 1)

        row = QHBoxLayout()
        self.session_label = QLabel("—")
        self.session_label.setStyleSheet("color:#8ea0b6;")
        row.addWidget(self.session_label, 1)
        export = QPushButton("Export CSV…")
        export.clicked.connect(self._export_log)
        clear = QPushButton("Clear log")
        clear.clicked.connect(self._clear_log)
        row.addWidget(export)
        row.addWidget(clear)
        layout.addLayout(row)
        return page

    @staticmethod
    def _wrap(layout) -> QWidget:
        w = QWidget()
        w.setLayout(layout)
        return w

    # ============================================================ wiring

    def _wire_engine(self) -> None:
        self.engine.snapshot_ready.connect(self._on_snapshot)
        self.engine.cards_counted.connect(self._on_cards)
        self.engine.debug_frame.connect(self._on_debug_frame)
        self.engine.stats_ready.connect(self._on_stats)
        self.engine.status.connect(self.statusBar().showMessage)
        self.engine.failed.connect(self._on_error)
        self.engine.profile_changed.connect(self._on_profile_changed)
        self.engine.table_read.connect(self._on_table_read)
        self._refresh_mode_badge()
        self._refresh_profile_combo()
        if self.engine.active_profile is not None:
            self._on_profile_changed(self.engine.active_profile, 1.0, "loaded from settings")

    def _install_shortcuts(self) -> None:
        for keys, slot in (
            ("Ctrl+R", self._new_shoe),
            ("Ctrl+N", self.engine.new_round),
            ("Ctrl+Z", self._undo),
            ("Ctrl+P", self._toggle_watch),
        ):
            QShortcut(QKeySequence(keys), self, activated=slot)

    # ========================================================== handlers

    def _on_snapshot(self, snap: CountSnapshot) -> None:
        self._last_snapshot = snap
        colour = count_colour(snap.true_count)

        self.tile_tc.set(f"{snap.true_count:+.1f}", colour,
                         f"{SYSTEM_NAME} · {snap.decks_remaining:.2f} decks left")

        self.tile_rc.set(f"{snap.running_count:+g}", "#dbe3ec",
                         f"{snap.cards_seen} cards seen")
        if snap.bet_units == 0:
            self.tile_bet.set("SIT OUT", "#f87171", "count is against you")
        else:
            self.tile_bet.set(f"{snap.bet_units}u", colour,
                              f"{snap.bet_amount:,.0f} at {self.cfg.game.unit_size:g}/unit")
        self.tile_decks.set(f"{snap.decks_remaining:.2f}", "#dbe3ec",
                            f"{snap.cards_remaining} cards left")
        edge_colour = "#4ade80" if snap.advantage_pct > 0 else "#94a3b8"
        self.tile_edge.set(f"{snap.advantage_pct:+.2f}%", edge_colour,
                           "estimate, Hi-Lo style ramp")

        self.pen_bar.setValue(int(snap.penetration * 100))
        warn = ""
        if snap.penetration >= self.cfg.game.penetration_warn:
            warn = "  —  deep in the shoe, a shuffle is likely soon"
        self.shoe_label.setText(
            f"{snap.cards_seen} / {snap.total_cards} cards dealt"
            f"  •  {snap.decks_remaining:.2f} decks behind the cut{warn}")

        per_rank = int(round(self.cfg.game.decks * 4))
        for col, rank in enumerate(RANKS):
            seen = snap.rank_counts.get(rank, 0)
            left = max(0, per_rank - seen)
            for row, val in ((0, seen), (1, left)):
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.comp_table.setItem(row, col, item)

        self.ace_label.setText(
            f"Aces: {snap.aces_seen} seen, {snap.aces_remaining} left "
            f"(expected {4 * snap.decks_remaining:.1f} for the cards behind the cut)")

        if self.overlay is not None:
            self.overlay.apply_snapshot(snap)

        self._update_advice()

    def _on_cards(self, events: List[CardEvent]) -> None:
        snap = self.engine.snapshot()
        for ev in events:
            colour = "red" if ev.is_red else ("black" if ev.is_red is False else "?")
            self.card_log.append((time.strftime("%H:%M:%S"), ev.rank, colour,
                                  snap.running_count, snap.true_count))
            row = self.log_table.rowCount()
            self.log_table.insertRow(row)
            for col, val in enumerate((self.card_log[-1][0], ev.rank, colour,
                                       f"{snap.running_count:+g}",
                                       f"{snap.true_count:+.1f}")):
                self.log_table.setItem(row, col, QTableWidgetItem(str(val)))
        if events:
            self.log_table.scrollToBottom()
            names = " ".join(e.rank for e in events)
            self.statusBar().showMessage(f"Counted: {names}", 2500)
            self.session_label.setText(
                f"{len(self.card_log)} cards logged this session")

    def _on_debug_frame(self, frame: np.ndarray) -> None:
        if not self.debug_check.isChecked():
            return
        pix = bgr_to_pixmap(frame).scaled(
            self.debug_view.width(), self.debug_view.height(),
            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.debug_view.setPixmap(pix)

    def _on_stats(self, stats: EngineStats) -> None:
        if stats.mode == "gemini":
            self.perf_label.setText(
                f"Gemini  •  {stats.reads} reads"
                + (f" ({stats.read_failures} failed)" if stats.read_failures else "")
                + f"  •  {stats.read_ms:.0f} ms  •  ~${stats.cost:.3f}"
                f"  •  {stats.rounds} rounds")
            self.read_status.setText(stats.table or "—")
            if stats.table and stats.reads:
                self.pipeline_label.setText(
                    f"<span style='color:#4ade80'>Gemini reading the table</span> — "
                    f"{stats.table}")
            else:
                self.pipeline_label.setText(
                    f"<span style='color:#fbbf24'>{stats.table or 'waiting'}</span>")
            self._set_diag_alert(bool(stats.read_failures) and stats.reads > 0
                                 and stats.read_failures == stats.reads)
            return

        self.perf_label.setText(
            f"{stats.fps:.1f} fps  •  {stats.detect_ms:.0f} ms  •  "
            f"{stats.detections} glyphs / {stats.candidates} candidates  •  "
            f"{stats.tracks} tracks  •  {stats.rounds} rounds")

        # Say which stage is empty, in words, on the Count tab itself.
        if stats.templates == 0:
            msg = ("<span style='color:#f87171'>No card templates — nothing can "
                   "be counted.</span> Press <b>Train templates…</b>, load some "
                   "screenshots of the table, label the ranks and suits, then "
                   "<b>Save as table profile</b>.")
        elif stats.candidates == 0:
            msg = ("<span style='color:#f87171'>No glyph candidates in frame</span> "
                   "— the capture region, the ink threshold or the glyph-height "
                   "window is wrong.")
        elif stats.detections == 0:
            msg = (f"<span style='color:#fbbf24'>{stats.candidates} candidates "
                   f"but nothing recognised</span> — templates do not match this "
                   f"table's card art.")
        else:
            msg = (f"<span style='color:#4ade80'>reading {stats.detections} "
                   f"cards</span> from {stats.candidates} candidates at "
                   f"{stats.fps:.1f} fps · {stats.rounds} rounds seen")
        self.pipeline_label.setText(msg)
        self._set_diag_alert(stats.detections == 0 and not self.engine.paused)

    def _run_diagnosis(self) -> None:
        from counter.diagnose import diagnose, diagnose_gemini

        try:
            frame = self.engine.capture.grab()
        except Exception as exc:
            QMessageBox.critical(self, "Capture failed", str(exc))
            return

        # Diagnose whichever pipeline is actually producing the count.
        if self.engine.using_gemini:
            self.statusBar().showMessage("Taking a test reading…", 3000)
            report = diagnose_gemini(frame, self.cfg, self.engine.reader,
                                     book=self.engine.book)
        else:
            prof = self.engine.active_profile
            report = diagnose(
                frame, self.cfg, self.engine.store,
                profile_name=prof.describe() if prof else "none (not identified)",
                fps=self.engine.stats.fps,
            )
        self._show_diagnosis(report)

    def _show_diagnosis(self, report) -> None:
        from PyQt6.QtWidgets import QDialog, QDialogButtonBox

        dlg = QDialog(self)
        dlg.setWindowTitle("Diagnosis")
        dlg.resize(760, 620)
        lay = QVBoxLayout(dlg)

        colours = {"ok": "#4ade80", "warn": "#fbbf24", "fail": "#f87171",
                   "info": "#8ea0b6"}
        rows = []
        for s in report.stages:
            c = colours.get(s.state, "#dbe3ec")
            rows.append(
                f"<div style='margin-bottom:8px'>"
                f"<span style='color:{c}'><b>{s.icon} {s.name}</b></span><br>"
                f"<span style='color:#c8d3e0'>{s.detail}</span>"
                + (f"<br><span style='color:#8ea0b6'>→ {s.fix}</span>"
                   if s.fix and s.state in ("fail", "warn") else "")
                + "</div>")

        body = QTextEdit()
        body.setReadOnly(True)
        body.setHtml(
            "".join(rows)
            + "<hr><div style='margin-top:6px'><b>Verdict</b><br>"
            + f"<span style='color:#e6edf5'>{report.verdict}</span></div>"
            + (f"<div style='margin-top:8px'><b>What to do</b><br>"
               f"<span style='color:#4ade80'>{report.fix}</span></div>"
               if report.fix else "")
            + (f"<div style='margin-top:10px;color:#6b7a8d'>Saved "
               f"{len(report.artifacts)} images to data/diagnostics/ — send these "
               f"if you want them looked at.</div>" if report.artifacts else ""))
        lay.addWidget(body, 1)

        buttons = QDialogButtonBox()
        copy_btn = buttons.addButton("Copy report",
                                     QDialogButtonBox.ButtonRole.ActionRole)
        train_btn = buttons.addButton("Open trainer",
                                      QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Close)

        def do_copy() -> None:
            from PyQt6.QtWidgets import QApplication
            QApplication.clipboard().setText(report.as_text())
            self.statusBar().showMessage("Diagnosis copied to the clipboard", 4000)

        copy_btn.clicked.connect(do_copy)
        train_btn.clicked.connect(lambda: (dlg.accept(), self._open_trainer()))
        buttons.rejected.connect(dlg.reject)
        buttons.accepted.connect(dlg.accept)
        lay.addWidget(buttons)
        dlg.exec()

    def _on_error(self, message: str) -> None:
        self.statusBar().showMessage(message, 6000)

    # -- controls ------------------------------------------------------

    def _toggle_watch(self) -> None:
        paused = not self.engine.paused
        self.engine.set_paused(paused)
        self.watch_btn.setText("Resume watching" if paused else "Pause watching")
        self.watch_btn.setObjectName("" if paused else "primary")
        self.watch_btn.setStyleSheet(self.watch_btn.styleSheet())
        self.setStyleSheet(STYLE)
        if self.overlay:
            self.overlay.set_status("paused" if paused else "watching")

    def _new_shoe(self) -> None:
        self.engine.reset_shoe()

    def _undo(self) -> None:
        rank = self.engine.undo_card()
        if rank:
            self.statusBar().showMessage(f"Removed a {rank} from the count", 2500)
            if self.log_table.rowCount():
                self.log_table.removeRow(self.log_table.rowCount() - 1)
            if self.card_log:
                self.card_log.pop()

    def _on_deck_combo(self, index: int) -> None:
        value = self.deck_combo.itemData(index)
        self.deck_spin.setVisible(value is None)
        if value is not None:
            self.engine.set_decks(float(value))

    def _on_deck_spin(self, value: float) -> None:
        if self.deck_combo.currentData() is None:
            self.engine.set_decks(float(value))

    def _on_monitor(self, index: int) -> None:
        self.cfg.capture.monitor = index
        self.engine.reconfigure_capture()

    def _region_text(self) -> str:
        r = self.cfg.capture.region
        return f"{r[2]}×{r[3]} at ({r[0]}, {r[1]})" if r else "whole monitor"

    def _pick_region(self) -> None:
        from .region_selector import pick_region
        self.hide()
        if self.overlay:
            self.overlay.hide()
        QTimer.singleShot(180, lambda: self._finish_pick(pick_region))

    def _finish_pick(self, picker) -> None:
        region = picker()
        self.show()
        if self.overlay and self.cfg.ui.overlay_enabled:
            self.overlay.show()
        if region:
            self.cfg.capture.region = region
            self.region_label.setText(self._region_text())
            self.engine.reconfigure_capture()
            self.statusBar().showMessage(f"Watching {self._region_text()}", 4000)

    def _clear_region(self) -> None:
        self.cfg.capture.region = None
        self.region_label.setText(self._region_text())
        self.engine.reconfigure_capture()

    # -- screen or real table ---------------------------------------------

    def _set_row_visible(self, field: QWidget, visible: bool) -> None:
        label = self.capture_form.labelForField(field)
        field.setVisible(visible)
        if label is not None:
            label.setVisible(visible)

    def _apply_source_visibility(self) -> None:
        """Show only the controls that mean anything for the chosen source."""
        camera = self.cfg.capture.is_camera
        self._set_row_visible(self.camera_row, camera)
        self._set_row_visible(self.monitor_combo, not camera)
        self._set_row_visible(self.region_row, not camera)
        # A camera is always pointed at real cards; the question only arises
        # for a screen, which could be showing either kind of table.
        self._set_row_visible(self.kind_combo, not camera)

    def _refresh_cameras(self, force: bool = False) -> None:
        """Fill the camera list. Probing is slow, so it is done on demand."""
        if self._cameras is not None and not force:
            return
        self.statusBar().showMessage("Looking for cameras…")
        QApplication.processEvents()
        self._cameras = list_cameras()
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        if self._cameras:
            for cam, text in zip(self._cameras, describe_cameras(self._cameras)):
                self.camera_combo.addItem(text, cam["index"])
            wanted = self.camera_combo.findData(self.cfg.capture.camera_index)
            self.camera_combo.setCurrentIndex(max(0, wanted))
        else:
            self.camera_combo.addItem("(no camera found)", -1)
        self.camera_combo.blockSignals(False)
        self.statusBar().showMessage(
            f"{len(self._cameras)} camera(s) found" if self._cameras
            else "No camera found — check it is plugged in and not in use", 6000)

    def _on_source(self, index: int) -> None:
        source = self.source_combo.itemData(index) or "screen"
        if source == "camera":
            self._refresh_cameras()
            if not self._cameras:
                # Nothing to switch to; put the control back rather than leave
                # the app watching a source that cannot produce a frame.
                self.source_combo.blockSignals(True)
                self.source_combo.setCurrentIndex(0)
                self.source_combo.blockSignals(False)
                QMessageBox.warning(
                    self, "No camera",
                    "No camera was found.\n\nPlug one in, close any other app "
                    "using it, then press Rescan.")
                return
            chosen = self.camera_combo.currentData()
            if chosen is not None and chosen >= 0:
                self.cfg.capture.camera_index = int(chosen)
        self.cfg.capture.source = source
        self._apply_source_visibility()
        self.engine.set_source(source, self.cfg.capture.camera_index)
        self._refresh_mode_badge()

    def _on_table_kind(self, index: int) -> None:
        kind = self.kind_combo.itemData(index) or "live"
        self.cfg.game.table_kind = kind
        self.engine.set_table_kind(kind)
        self._refresh_mode_badge()
        if kind == "digital":
            QMessageBox.information(
                self, "Counting does not beat electronic blackjack",
                "Electronic (RNG) blackjack shuffles a fresh deck for every "
                "hand.\n\nNothing carries from one hand to the next, so the "
                "count can never go anywhere and no bet spread gains an edge. "
                "The counter will still read the table and advise basic "
                "strategy, but the count is for interest only.\n\n"
                "Card counting only works where a real shoe is dealt down — "
                "a live-dealer table, or a physical one.")

    def _on_camera(self, index: int) -> None:
        chosen = self.camera_combo.itemData(index)
        if chosen is None or chosen < 0:
            return
        self.cfg.capture.camera_index = int(chosen)
        if self.cfg.capture.is_camera:
            self.engine.reconfigure_capture()

    # -- live play advice -------------------------------------------------

    MOVE_COLOURS = {
        "Stand": "#38bdf8", "Hit": "#fbbf24", "Double": "#4ade80",
        "Split": "#a78bfa", "Surrender": "#f87171", "Blackjack": "#4ade80",
    }

    def _on_table_read(self, state) -> None:
        """Advise on whatever hand is on the table, as it is dealt."""
        self._live_state = state
        snap = self._last_snapshot
        tc = snap.true_count if snap else 0.0

        if state is None or state.is_empty:
            self._show_move(None, "—", "Table is clear. Bet by the count above.")
            return

        upcard = state.dealer_upcard
        hands = [h for h in state.player_hands if h.visible]
        if upcard is None or not hands:
            shown = state.describe()
            self._show_move(
                None, shown,
                "Dealer is drawing — the decision has passed."
                if state.dealer and len(state.dealer.visible) > 1
                else "Waiting for the deal to finish.")
            return

        # With split hands, advise on the first that still has only two cards;
        # otherwise the leftmost. Anything cleverer needs to know which hand is
        # active, which the pixels do not say.
        hand = next((h for h in hands if len(h.visible) == 2), hands[0])
        cards = hand.visible
        rules = Rules(decks=self.cfg.game.decks,
                      hits_soft_17=self.cfg.game.dealer_hits_soft_17,
                      das=self.cfg.game.double_after_split,
                      surrender=self.cfg.game.surrender_allowed)
        advice = advise(cards, upcard, tc, rules, use_deviations=True)

        total, soft = hand_value(cards)
        label = (f"{' '.join(cards)}  =  {'soft ' if soft else ''}{total}"
                 f"   vs dealer {upcard}")
        bits = []
        if advice.deviation:
            bits.append(f"<span style='color:#4ade80'><b>Index play:</b> "
                        f"{advice.deviation}</span> — basic strategy would "
                        f"{advice.basic_action.lower()}")
        else:
            bits.append(f"Basic strategy, true count {tc:+.1f}")
        if advice.insurance:
            bits.append("<span style='color:#4ade80'><b>Take insurance</b></span>")
        if len(hands) > 1:
            bits.append(f"{len(hands)} player hands on the table — advising on "
                        f"{hand.key}")
        self._show_move(advice.action, label, "<br>".join(bits))

    def _show_move(self, action, hand_text: str, why: str) -> None:
        colour = self.MOVE_COLOURS.get(action or "", "#6b7a8d")
        self.tile_move.set((action or "—").upper(), colour, "")
        self.move_hand.setText(hand_text)
        self.move_why.setText(why)
        if self.overlay is not None:
            self.overlay.set_move(action, colour)

    # -- screen reading -------------------------------------------------

    def _refresh_mode_badge(self) -> None:
        if self.cfg.capture.is_camera:
            # Reading real cards is a different job from reading a screen, and
            # is always done locally, so it overrides the reader setting.
            self.mode_badge.setText(
                "Reading: <b style='color:#38bdf8'>Camera (real cards)</b>")
            return
        if not self.cfg.game.is_filmed:
            self.mode_badge.setText(
                "Reading: <b style='color:#fbbf24'>Electronic table "
                "(count cannot help)</b>")
            return
        if self.cfg.reader.mode == "gemini":
            ready = self.engine.reader.ready
            colour = "#4ade80" if ready else "#f87171"
            text = "Gemini" if ready else "Gemini (no key)"
        else:
            colour = "#4ade80"
            text = "Local"
        self.mode_badge.setText(
            f"Reading: <b style='color:{colour}'>{text}</b>")

    def _on_reader_mode(self, index: int) -> None:
        mode = self.mode_combo.itemData(index) or "gemini"
        self.engine.set_reader_mode(mode)
        gemini = mode == "gemini"
        for w in (self.api_key_edit, self.model_edit):
            w.setEnabled(gemini)
        self._refresh_mode_badge()
        self.statusBar().showMessage(
            "Gemini reads the table and the count is derived by diffing readings"
            if gemini else "Reading locally with template matching — less "
            "accurate, kept for offline use", 6000)

    def _update_exclusions(self) -> None:
        """Tell the engine which screen pixels belong to this app.

        The HUD floats over the game on purpose, so a whole-monitor capture
        contains it. Left in, the counter reads its own digits back.
        """
        rects = []
        if self.overlay is not None and self.overlay.isVisible():
            geo = self.overlay.frameGeometry()
            screen = self.overlay.screen() or self.screen()
            dpr = float(screen.devicePixelRatio()) if screen else 1.0
            rects.append((int(geo.x() * dpr), int(geo.y() * dpr),
                          int(geo.width() * dpr), int(geo.height() * dpr)))
        self.engine.exclusion_rects = rects

    def _apply_reader_settings(self) -> None:
        self.cfg.reader.api_key = self.api_key_edit.text().strip()
        self.cfg.reader.model = self.model_edit.text().strip() or "gemini-2.5-flash"
        self.engine.apply_reader_settings()
        reason = self.engine.reader.unavailable_reason()
        self.read_status.setText(reason or "ready")

    # -- table profiles -------------------------------------------------

    def _refresh_profile_combo(self) -> None:
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        self.profile_combo.addItem("Auto-detect", None)
        for prof in self.engine.profile_store.list():
            tag = {"bundled": " [built-in]", "registry": " [registry]"}.get(prof.source, "")
            self.profile_combo.addItem(prof.describe() + tag, prof.id)
        active = self.engine.active_profile
        if active is not None and not self.cfg.profiles.auto_identify:
            idx = self.profile_combo.findData(active.id)
            self.profile_combo.setCurrentIndex(max(0, idx))
        else:
            self.profile_combo.setCurrentIndex(0)
        self.profile_combo.blockSignals(False)

    def _on_profile_changed(self, profile: Optional[Profile],
                            conf: float, why: str) -> None:
        if profile is None:
            self.table_label.setText("Table: unknown")
            self.profile_status.setText(
                "<b style='color:#fbbf24'>This table is not recognised.</b><br>"
                "Open <i>Train templates…</i>, label the ranks and the suit pips, "
                "then press <i>Save as new table profile</i>. It will be applied "
                "automatically from then on.")
        else:
            pct = int(conf * 100)
            colour = "#4ade80" if conf >= 0.7 else "#fbbf24"
            self.table_label.setText(f"Table: {profile.name}")
            self.profile_status.setText(
                f"<b style='color:{colour}'>{profile.describe()}</b> — {why}.<br>"
                f"<span style='color:#8ea0b6'>{profile.id} · v{profile.version} · "
                f"{profile.source} · confidence {pct}%</span>")
            self._sync_detect_widgets()
        self._refresh_profile_combo()
        self._refresh_template_status()

    def _sync_detect_widgets(self) -> None:
        """Push profile-applied detection values back into the Setup spinboxes."""
        d = self.cfg.detect
        for widget, value in ((self.thresh_spin, d.match_threshold),
                              (self.block_spin, d.ink_block_size),
                              (self.offset_spin, d.ink_offset),
                              (self.bright_spin, d.min_card_brightness),
                              (self.glyph_min_spin, d.glyph_min_h),
                              (self.glyph_max_spin, d.glyph_max_h)):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)

    def _on_profile_selected(self, index: int) -> None:
        pid = self.profile_combo.itemData(index)
        size = None
        region = self.cfg.capture.region
        if region and len(region) == 4:
            size = (region[2], region[3])
        if pid is None:
            self.cfg.profiles.auto_identify = True
            self.engine.set_active_profile(None)
        else:
            self.cfg.profiles.auto_identify = False
            self.engine.set_active_profile(pid, size)

    def _identify_now(self) -> None:
        self.cfg.profiles.auto_identify = True
        self.engine.identify_now()
        self.statusBar().showMessage("Fingerprinting the table…", 4000)

    def _on_registry_changed(self) -> None:
        url = self.registry_edit.text().strip()
        self.cfg.profiles.registry_url = url
        self.engine.registry.base_url = url.rstrip("/")
        self.statusBar().showMessage(
            f"Profile registry set to {url}" if url
            else "Registry cleared — using local profiles only", 4000)

    def _current_profile_id(self) -> Optional[str]:
        pid = self.profile_combo.currentData()
        if pid:
            return pid
        return self.engine.active_profile.id if self.engine.active_profile else None

    def _export_profile(self) -> None:
        pid = self._current_profile_id()
        if not pid:
            QMessageBox.information(self, "No profile", "There is no profile to export.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export table profile", f"{pid}.zip", "Profile bundle (*.zip)")
        if not path:
            return
        out = self.engine.profile_store.export(pid, Path(path))
        if out is None:
            QMessageBox.warning(self, "Export failed", "Could not write that bundle.")
        else:
            self.statusBar().showMessage(f"Exported {pid} to {out}", 5000)

    def _import_profile(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import table profile", "", "Profile bundle (*.zip)")
        if not path:
            return
        prof = self.engine.profile_store.import_zip(Path(path))
        if prof is None:
            QMessageBox.warning(
                self, "Import failed",
                "That file is not a valid profile bundle.")
            return
        self._refresh_profile_combo()
        self.statusBar().showMessage(f"Imported {prof.describe()}", 5000)
        self.engine.identify_now()

    def _delete_profile(self) -> None:
        pid = self.profile_combo.currentData()
        if not pid:
            QMessageBox.information(
                self, "Nothing selected",
                "Pick a specific profile in the list to delete it.")
            return
        prof = self.engine.profile_store.get(pid)
        if prof is not None and prof.source == "bundled":
            QMessageBox.information(
                self, "Built-in profile",
                "Built-in profiles cannot be deleted.")
            return
        if QMessageBox.question(
                self, "Delete profile?",
                f"Delete '{pid}' and its templates?") != QMessageBox.StandardButton.Yes:
            return
        if self.engine.profile_store.delete(pid):
            self._refresh_profile_combo()
            self.engine.identify_now()
            self.statusBar().showMessage(f"Deleted {pid}", 4000)

    def _auto_glyph_height(self) -> None:
        rng = self.engine.detector.suggest_glyph_height_range()
        if rng is None:
            QMessageBox.information(
                self, "No templates yet",
                "Train some templates first — the height window is derived from them.")
            return
        lo, hi = rng
        self.glyph_min_spin.setValue(lo)
        self.glyph_max_spin.setValue(hi)
        self.statusBar().showMessage(
            f"Only glyphs {lo}–{hi}px tall will be considered — "
            f"UI text outside that range is now ignored", 7000)

    def _toggle_debug(self, enabled: bool) -> None:
        self.cfg.ui.show_debug_view = enabled
        self.engine.set_debug(enabled)
        if not enabled:
            self.debug_view.clear()
            self.debug_view.setText("preview off")

    def _apply_bet_settings(self) -> None:
        g = self.cfg.game
        g.unit_size = self.unit_spin.value()
        g.max_units = self.max_units_spin.value()
        g.units_per_tc = self.per_tc_spin.value()
        g.spread_start_tc = self.start_tc_spin.value()
        wong = self.wong_spin.value()
        g.wong_out_below = None if wong <= -9.99 else wong
        g.true_count_rounding = self.rounding_combo.currentText()
        self.engine.apply_ramp()
        self._refresh_ramp_table()

    def _refresh_ramp_table(self) -> None:
        rows = self.engine.shoe.ramp.table(-3, 7)
        self.ramp_table.setRowCount(len(rows))
        for i, (tc, units, amount) in enumerate(rows):
            cells = [f"{tc:+d}", "sit out" if units == 0 else f"{units}",
                     "—" if units == 0 else f"{amount:,.0f}"]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.ramp_table.setItem(i, col, item)

    def _toggle_overlay(self, enabled: bool) -> None:
        self.cfg.ui.overlay_enabled = enabled
        if enabled:
            if self.overlay is None:
                self.overlay = Overlay(self.cfg.ui.overlay_opacity,
                                       self.cfg.ui.overlay_scale)
                self.overlay.moved.connect(self._on_overlay_moved)
                pos = self.cfg.ui.overlay_pos
                if pos and len(pos) == 2:
                    self.overlay.move(pos[0], pos[1])
                else:
                    self.overlay.move(40, 40)
                if self.cfg.ui.overlay_click_through:
                    self.overlay.set_click_through(True)
            self.overlay.show()
            if self._last_snapshot:
                self.overlay.apply_snapshot(self._last_snapshot)
        elif self.overlay is not None:
            self.overlay.hide()
        # The HUD's rectangle has changed; keep it out of the captured frame.
        QTimer.singleShot(0, self._update_exclusions)

    def _apply_overlay_settings(self) -> None:
        self.cfg.ui.overlay_opacity = self.opacity_spin.value()
        self.cfg.ui.overlay_click_through = self.click_through_check.isChecked()
        if self.overlay is None:
            return
        self.overlay.setWindowOpacity(self.cfg.ui.overlay_opacity)
        self.overlay.set_click_through(self.cfg.ui.overlay_click_through)
        if self.cfg.ui.overlay_click_through:
            self.statusBar().showMessage(
                "HUD is click-through — untick the box in Setup to move it again", 6000)

    def _on_overlay_moved(self, x: int, y: int) -> None:
        self.cfg.ui.overlay_pos = [x, y]
        self._update_exclusions()

    def _open_trainer(self) -> None:
        dlg = TrainerDialog(self.cfg, self,
                            profile_store=self.engine.profile_store,
                            profile=self.engine.active_profile)
        dlg.templates_changed.connect(self.engine.reload_templates)
        dlg.exec()
        # The trainer may have created a profile; adopt it and reload.
        if dlg.profile is not None and (self.engine.active_profile is None
                                        or dlg.profile.id != self.engine.active_profile.id):
            self.cfg.profiles.auto_identify = False
            region = self.cfg.capture.region
            size = (region[2], region[3]) if region and len(region) == 4 else None
            self.engine.set_active_profile(dlg.profile.id, size)
        else:
            self.engine.reload_templates()
        self._refresh_profile_combo()
        self._refresh_template_status()

    def _refresh_template_status(self) -> None:
        prof = self.engine.active_profile
        directory = prof.template_dir if prof is not None else self.cfg.template_dir()
        store = TemplateStore(directory).load()
        if store.is_empty:
            self.template_banner.setText(
                "<b>No card templates for this table.</b> Open <i>Train templates…</i>, "
                "grab a frame, label the rank glyphs and the suit pips, then press "
                "<i>Save as new table profile</i> so it is recognised automatically "
                "next time. Nothing is counted until templates exist.")
            self.template_banner.show()
        elif store.all_synthetic():
            self.template_banner.setText(
                f"<b>Using the generic starter set</b> ({store.total} templates). "
                "It works on clean digital card art; for anything else, label a few real "
                "glyphs from your table for a large accuracy gain.")
            self.template_banner.show()
        elif store.missing_ranks():
            self.template_banner.setText(
                f"<b>Missing templates for:</b> {', '.join(store.missing_ranks())}. "
                "Those ranks will never be counted.")
            self.template_banner.show()
        else:
            self.template_banner.hide()

    # -- strategy ------------------------------------------------------

    def _add_hand_card(self, rank: str) -> None:
        self.player_hand.append(rank)
        self._update_advice()

    def _pop_hand_card(self) -> None:
        if self.player_hand:
            self.player_hand.pop()
        self._update_advice()

    def _clear_hand(self) -> None:
        self.player_hand.clear()
        self._update_advice()

    def _set_dealer(self, rank: str) -> None:
        self.dealer_up = None if self.dealer_up == rank else rank
        for r, btn in self.dealer_buttons.items():
            btn.setChecked(r == self.dealer_up)
        self._update_advice()

    def _update_advice(self) -> None:
        if not hasattr(self, "advice_tile"):
            return
        snap = self._last_snapshot
        tc = snap.true_count if snap else 0.0

        total, soft = hand_value(self.player_hand) if self.player_hand else (0, False)
        self.hand_display.setText(
            (" ".join(self.player_hand) + f"   =  {'soft ' if soft else ''}{total}")
            if self.player_hand else "—")

        rules = Rules(decks=self.cfg.game.decks,
                      hits_soft_17=self.cfg.game.dealer_hits_soft_17,
                      das=self.cfg.game.double_after_split,
                      surrender=self.cfg.game.surrender_allowed)

        if self.player_hand and self.dealer_up:
            adv = advise(self.player_hand, self.dealer_up, tc, rules,
                         use_deviations=True)
            colour = {"Stand": "#38bdf8", "Hit": "#fbbf24", "Double": "#4ade80",
                      "Split": "#a78bfa", "Surrender": "#f87171"}.get(adv.action, "#dbe3ec")
            self.advice_tile.set(adv.action.upper(), colour,
                                 f"vs dealer {self.dealer_up}")
            bits = []
            if adv.deviation:
                bits.append(f"<span style='color:#4ade80'><b>Index play:</b> "
                            f"{adv.deviation}</span> (basic strategy says {adv.basic_action})")
            else:
                bits.append(f"Basic strategy: <b>{adv.basic_action}</b>")
            if adv.insurance:
                bits.append("<span style='color:#4ade80'><b>Take insurance</b> "
                            "— true count is +3 or better.</span>")
            elif self.dealer_up == "A":
                bits.append("Decline insurance (needs TC ≥ +3).")
            if adv.note:
                bits.append(f"<i>{adv.note}</i>")
            bits.append(f"True count {tc:+.1f} • {self.cfg.game.decks:g} decks • "
                        f"{'H17' if rules.hits_soft_17 else 'S17'}"
                        f"{', DAS' if rules.das else ''}"
                        f"{', LS' if rules.surrender else ''}")
            self.advice_detail.setText("<br>".join(bits))
        else:
            self.advice_tile.set("—", "#dbe3ec", "")
            self.advice_detail.setText("Pick your cards and the dealer upcard.")

        live = deviation_watchlist(tc, limit=20)
        if live:
            self.dev_list.setHtml(
                "<ul>" + "".join(f"<li>{label}</li>" for label, _ in live) + "</ul>")
        else:
            self.dev_list.setHtml(
                "<i>No index plays are in effect at this count — play basic strategy.</i>")

    # -- log -----------------------------------------------------------

    def _export_log(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export card log", "card_log.csv", "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["time", "rank", "colour", "running_count", "true_count"])
            writer.writerows(self.card_log)
        self.statusBar().showMessage(f"Exported {len(self.card_log)} cards", 4000)

    def _clear_log(self) -> None:
        self.card_log.clear()
        self.log_table.setRowCount(0)
        self.session_label.setText("—")

    # -- shutdown ------------------------------------------------------

    def closeEvent(self, event) -> None:
        self.engine.stop()
        self.engine.wait(2500)
        if self.overlay is not None:
            self.overlay.close()
        try:
            self.cfg.save()
        except OSError:
            pass
        super().closeEvent(event)
