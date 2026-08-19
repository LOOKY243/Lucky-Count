"""Template training window.

Card art differs from site to site, so recognition is only as good as the
templates. The awkward part is that no single frame of a blackjack table shows
all thirteen ranks, so training is inherently a multi-frame job.

This window therefore holds a whole set of shots at once -- grabbed live or
opened from disk -- finds every glyph-shaped blob of ink across all of them,
and **clusters** those blobs by appearance. Every '8' on every frame lands in
one cluster, so labelling is one click per distinct glyph rather than one per
card: about seventeen clicks (thirteen ranks plus four suits) for a whole site,
and each label banks several real samples for free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QPoint, QRect, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor, QIcon, QImage, QKeyEvent, QMouseEvent, QPainter, QPen, QPixmap,
)
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QGroupBox, QHBoxLayout,
    QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QPushButton, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from counter import fingerprint as fp
from counter.capture import grab_once
from counter.config import AppConfig
from counter.counting import RANKS
from counter.detection import (
    CardDetector, _component_boxes, _merge_horizontal, glyph_score, preprocess,
)
from counter.profiles import Profile, ProfileStore, ScaledDetect
from counter.templates import (
    JUNK_CLASS, REJECT_CLASSES, REJECT_LABELS, SUIT_CLASS, TemplateStore,
    normalise_mask,
)

# Keyboard shortcut -> rank or reject class.
KEY_TO_RANK = {
    Qt.Key.Key_A: "A", Qt.Key.Key_2: "2", Qt.Key.Key_3: "3", Qt.Key.Key_4: "4",
    Qt.Key.Key_5: "5", Qt.Key.Key_6: "6", Qt.Key.Key_7: "7", Qt.Key.Key_8: "8",
    Qt.Key.Key_9: "9", Qt.Key.Key_0: "10", Qt.Key.Key_T: "10",
    Qt.Key.Key_J: "J", Qt.Key.Key_Q: "Q", Qt.Key.Key_K: "K",
    Qt.Key.Key_S: SUIT_CLASS, Qt.Key.Key_X: JUNK_CLASS,
}

# Correlation above which two glyphs are the same character.
CLUSTER_THRESHOLD = 0.88
# Samples banked per label. More is sturdier, but detection cost grows with the
# template bank, so this stays small on purpose.
SAMPLES_PER_LABEL = 3


def drop_merged_parts(base: Sequence[Tuple[int, int, int, int]],
                      merged: Sequence[Tuple[int, int, int, int]]
                      ) -> List[Tuple[int, int, int, int]]:
    """Hide the pieces of a merged glyph so only the whole thing is labellable.

    A ten arrives as three candidates: the '1', the '0', and the merged '10'.
    Offering all three invites labelling a lone '0' as a ten -- and worse, a
    lone '0' clusters with 'Q', so one careless click poisons two ranks. The
    detector still scores every reading and lets non-max suppression choose;
    this only tidies what the human is asked to label.
    """
    kept: List[Tuple[int, int, int, int]] = []
    for (x, y, w, h) in base:
        inside = False
        for (mx, my, mw, mh) in merged:
            if mx <= x and my <= y and x + w <= mx + mw and y + h <= my + mh:
                if mw > w:                     # a genuine horizontal merge
                    inside = True
                    break
        if not inside:
            kept.append((x, y, w, h))
    return kept + list(merged)


def bgr_to_pixmap(frame: np.ndarray) -> QPixmap:
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    h, w, ch = rgb.shape
    image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image.copy())


@dataclass
class Shot:
    """One training frame and the glyph candidates found in it."""

    frame: np.ndarray
    ink: Optional[np.ndarray] = None
    boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    name: str = ""

    def crop(self, index: int) -> Optional[np.ndarray]:
        if self.ink is None or not (0 <= index < len(self.boxes)):
            return None
        x, y, w, h = self.boxes[index]
        return self.ink[max(0, y):y + h, max(0, x):x + w]


@dataclass
class GlyphCluster:
    """A group of candidates across all shots that look like the same glyph."""

    rep: np.ndarray                                  # padded representative mask
    members: List[Tuple[int, int]] = field(default_factory=list)
    label: Optional[str] = None


class ImageCanvas(QWidget):
    """Frame view with clickable candidate boxes and drag-to-select."""

    box_clicked = pyqtSignal(int)
    box_drawn = pyqtSignal(object)   # (x, y, w, h) in image coordinates

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(480, 320)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._pixmap: Optional[QPixmap] = None
        self.boxes: List[Tuple[int, int, int, int]] = []
        self.labels: List[str] = []
        self.highlight: List[bool] = []
        self.selected: int = -1
        self._drag_start: Optional[QPoint] = None
        self._drag_now: Optional[QPoint] = None

    def set_frame(self, frame: Optional[np.ndarray]) -> None:
        self._pixmap = bgr_to_pixmap(frame) if frame is not None else None
        self.update()

    def set_boxes(self, boxes: Sequence[Tuple[int, int, int, int]],
                  labels: Optional[Sequence[str]] = None,
                  highlight: Optional[Sequence[bool]] = None) -> None:
        self.boxes = list(boxes)
        self.labels = list(labels) if labels else [""] * len(self.boxes)
        self.highlight = list(highlight) if highlight else [False] * len(self.boxes)
        self.update()

    # -- coordinate mapping --------------------------------------------

    def _scale(self) -> float:
        if self._pixmap is None:
            return 1.0
        pw, ph = self._pixmap.width(), self._pixmap.height()
        if pw == 0 or ph == 0:
            return 1.0
        return min(self.width() / pw, self.height() / ph, 4.0)

    def _offset(self, scale: float) -> Tuple[float, float]:
        if self._pixmap is None:
            return 0.0, 0.0
        dw = self._pixmap.width() * scale
        dh = self._pixmap.height() * scale
        return max(0.0, (self.width() - dw) / 2), max(0.0, (self.height() - dh) / 2)

    def _to_image(self, pt: QPoint) -> Tuple[int, int]:
        scale = self._scale()
        ox, oy = self._offset(scale)
        return int((pt.x() - ox) / scale), int((pt.y() - oy) / scale)

    # -- painting ------------------------------------------------------

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(18, 20, 26))
        if self._pixmap is None:
            painter.setPen(QPen(QColor(120, 130, 145)))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Grab a frame or open screenshots to begin")
            painter.end()
            return

        scale = self._scale()
        ox, oy = self._offset(scale)
        painter.translate(ox, oy)
        painter.scale(scale, scale)
        painter.drawPixmap(0, 0, self._pixmap)

        pen_w = max(1.0, 1.6 / scale)
        for i, (x, y, w, h) in enumerate(self.boxes):
            if i == self.selected or (i < len(self.highlight) and self.highlight[i]):
                painter.setPen(QPen(QColor(74, 222, 128), pen_w * 2))
            elif self.labels[i]:
                painter.setPen(QPen(QColor(56, 189, 248), pen_w))
            else:
                painter.setPen(QPen(QColor(250, 204, 21, 200), pen_w))
            painter.drawRect(x, y, w, h)
            if self.labels[i]:
                painter.drawText(x, max(9, y - 3), self.labels[i])

        if self._drag_start and self._drag_now:
            painter.setPen(QPen(QColor(244, 114, 182), pen_w * 2, Qt.PenStyle.DashLine))
            painter.drawRect(QRect(self._drag_start, self._drag_now).normalized())
        painter.end()

    # -- mouse ---------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._pixmap is None or event.button() != Qt.MouseButton.LeftButton:
            return
        ix, iy = self._to_image(event.position().toPoint())
        for i, (x, y, w, h) in enumerate(self.boxes):
            if x <= ix <= x + w and y <= iy <= y + h:
                self.selected = i
                self.box_clicked.emit(i)
                self.update()
                return
        self._drag_start = QPoint(ix, iy)
        self._drag_now = QPoint(ix, iy)
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_start is not None:
            ix, iy = self._to_image(event.position().toPoint())
            self._drag_now = QPoint(ix, iy)
            self.update()

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        if self._drag_start is None or self._drag_now is None:
            return
        rect = QRect(self._drag_start, self._drag_now).normalized()
        self._drag_start = self._drag_now = None
        self.update()
        if rect.width() >= 4 and rect.height() >= 6:
            self.box_drawn.emit((rect.x(), rect.y(), rect.width(), rect.height()))


class TrainerDialog(QDialog):
    """Collect shots, label glyph clusters, save the result as a table profile."""

    templates_changed = pyqtSignal()

    def __init__(self, cfg: AppConfig, parent=None,
                 profile_store: Optional[ProfileStore] = None,
                 profile: Optional[Profile] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Card template training")
        self.resize(1220, 820)
        self.cfg = cfg
        self.profile_store = profile_store or ProfileStore().load()
        self.profile = profile
        # Train straight into the active profile when there is one, so a
        # correction on a live table is saved where the engine will find it.
        self.store = TemplateStore(
            profile.template_dir if profile is not None else cfg.template_dir()).load()

        self.shots: List[Shot] = []
        self.index: int = 0
        self.clusters: List[GlyphCluster] = []
        self.box_cluster: Dict[Tuple[int, int], int] = {}
        self._countdown = 0

        self._build()
        self._refresh_inventory()
        self._refresh_profile_label()
        self._refresh_progress()

    # -- layout --------------------------------------------------------

    def _build(self) -> None:
        root = QVBoxLayout(self)

        prof_bar = QHBoxLayout()
        self.profile_label = QLabel()
        self.profile_label.setStyleSheet("color:#8ea0b6;")
        prof_bar.addWidget(self.profile_label, 1)
        save_prof = QPushButton("Save as table profile…")
        save_prof.setToolTip(
            "Bundle these templates, the current detection settings and a\n"
            "fingerprint of the table into a profile. It will be recognised\n"
            "and applied automatically next time.")
        save_prof.clicked.connect(self._save_as_profile)
        prof_bar.addWidget(save_prof)
        root.addLayout(prof_bar)

        bar = QHBoxLayout()
        self.grab_btn = QPushButton("Grab frame")
        self.grab_btn.clicked.connect(lambda: self._grab(0))
        self.delay_btn = QPushButton("Grab in 5s")
        self.delay_btn.clicked.connect(lambda: self._grab(5))
        self.load_btn = QPushButton("Open screenshots…")
        self.load_btn.setToolTip("Select several images at once — that is the "
                                 "fastest way to cover all thirteen ranks.")
        self.load_btn.clicked.connect(self._load_files)
        self.clear_shots_btn = QPushButton("Clear shots")
        self.clear_shots_btn.clicked.connect(self._clear_shots)

        self.source_box = QComboBox()
        self.source_box.addItems(["Configured region", "Whole monitor"])
        self.show_ink = QCheckBox("Show ink mask")
        self.show_ink.toggled.connect(self._redraw)

        bar.addWidget(self.grab_btn)
        bar.addWidget(self.delay_btn)
        bar.addWidget(self.load_btn)
        bar.addWidget(self.clear_shots_btn)
        bar.addSpacing(12)
        bar.addWidget(QLabel("Source:"))
        bar.addWidget(self.source_box)
        bar.addSpacing(12)
        bar.addWidget(self.show_ink)
        bar.addStretch(1)
        self.prev_btn = QPushButton("◀")
        self.prev_btn.clicked.connect(lambda: self._step(-1))
        self.shot_label = QLabel("no shots")
        self.next_btn = QPushButton("▶")
        self.next_btn.clicked.connect(lambda: self._step(1))
        bar.addWidget(self.prev_btn)
        bar.addWidget(self.shot_label)
        bar.addWidget(self.next_btn)
        root.addLayout(bar)

        tune = QGroupBox("Ink extraction — adjust until only the card glyphs are outlined")
        tune_layout = QHBoxLayout(tune)
        self.block_spin = QSpinBox()
        self.block_spin.setRange(3, 151)
        self.block_spin.setSingleStep(2)
        self.block_spin.setValue(self.cfg.detect.ink_block_size)
        self.offset_spin = QSpinBox()
        self.offset_spin.setRange(-40, 60)
        self.offset_spin.setValue(self.cfg.detect.ink_offset)
        self.bright_spin = QSpinBox()
        self.bright_spin.setRange(0, 254)
        self.bright_spin.setValue(self.cfg.detect.min_card_brightness)
        for w in (self.block_spin, self.offset_spin, self.bright_spin):
            w.valueChanged.connect(self._reanalyse)
        tune_layout.addWidget(QLabel("Window"))
        tune_layout.addWidget(self.block_spin)
        tune_layout.addWidget(QLabel("Bias"))
        tune_layout.addWidget(self.offset_spin)
        tune_layout.addWidget(QLabel("Card brightness"))
        tune_layout.addWidget(self.bright_spin)
        tune_layout.addStretch(1)
        self.candidate_label = QLabel("0 candidates")
        tune_layout.addWidget(self.candidate_label)
        root.addWidget(tune)

        split = QSplitter(Qt.Orientation.Horizontal)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = ImageCanvas()
        self.canvas.box_clicked.connect(self._on_box_clicked)
        self.canvas.box_drawn.connect(self._on_box_drawn)
        left_layout.addWidget(self.canvas, 1)

        self.progress = QLabel()
        self.progress.setWordWrap(True)
        self.progress.setStyleSheet(
            "background:#141b24; border:1px solid #232b36; border-radius:6px; padding:6px;")
        left_layout.addWidget(self.progress)

        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#94a3b8; padding:2px;")
        self._set_default_hint()
        left_layout.addWidget(self.hint)

        rank_row = QHBoxLayout()
        rank_row.addWidget(QLabel("Assign selected:"))
        self.rank_combo = QComboBox()
        for r in RANKS:
            self.rank_combo.addItem(r, r)
        for c in REJECT_CLASSES:
            self.rank_combo.addItem(REJECT_LABELS[c], c)
        rank_row.addWidget(self.rank_combo)
        assign_btn = QPushButton("Save as template")
        assign_btn.clicked.connect(lambda: self._assign(self.rank_combo.currentData()))
        rank_row.addWidget(assign_btn)
        rank_row.addStretch(1)
        self.test_btn = QPushButton("Test recognition")
        self.test_btn.clicked.connect(self._test)
        rank_row.addWidget(self.test_btn)
        left_layout.addLayout(rank_row)
        split.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("Template inventory"))
        self.inventory = QListWidget()
        self.inventory.setIconSize(self.inventory.iconSize() * 2)
        right_layout.addWidget(self.inventory, 1)

        self.coverage = QLabel()
        self.coverage.setWordWrap(True)
        right_layout.addWidget(self.coverage)

        inv_btns = QHBoxLayout()
        for text, slot in (("Delete selected", self._delete_selected),
                           ("Starter set", self._generate_synthetic),
                           ("Clear all", self._clear_all)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            inv_btns.addWidget(b)
        right_layout.addLayout(inv_btns)
        right.setMaximumWidth(340)
        split.addWidget(right)
        split.setSizes([880, 340])
        root.addWidget(split, 1)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        done = QPushButton("Done")
        done.clicked.connect(self.accept)
        close_row.addWidget(done)
        root.addLayout(close_row)

    def _set_default_hint(self) -> None:
        self.hint.setText(
            "Click any yellow box, then press its key — A · 2-9 · 0 or T for ten · J Q K. "
            "Press S on a suit symbol and X on anything else you want ignored. "
            "Every matching glyph across all your shots is labelled at once.")

    # -- shots ---------------------------------------------------------

    @property
    def shot(self) -> Optional[Shot]:
        if 0 <= self.index < len(self.shots):
            return self.shots[self.index]
        return None

    @property
    def frame(self) -> Optional[np.ndarray]:
        s = self.shot
        return s.frame if s else None

    def _add_shot(self, frame: np.ndarray, name: str = "") -> None:
        self.shots.append(Shot(frame=frame, name=name or f"shot {len(self.shots) + 1}"))
        self.index = len(self.shots) - 1
        self._reanalyse()

    def _clear_shots(self) -> None:
        self.shots = []
        self.index = 0
        self.clusters = []
        self.box_cluster = {}
        self.canvas.set_frame(None)
        self.canvas.set_boxes([])
        self._refresh_shot_label()
        self._refresh_progress()

    def _step(self, delta: int) -> None:
        if not self.shots:
            return
        self.index = (self.index + delta) % len(self.shots)
        self._redraw()
        self._refresh_shot_label()

    def _refresh_shot_label(self) -> None:
        if not self.shots:
            self.shot_label.setText("no shots")
        else:
            self.shot_label.setText(f"{self.index + 1} / {len(self.shots)}")

    def _grab(self, delay: int) -> None:
        if delay <= 0:
            self._do_grab()
            return
        self._countdown = delay
        self.delay_btn.setEnabled(False)
        timer = QTimer(self)

        def tick() -> None:
            self._countdown -= 1
            if self._countdown <= 0:
                timer.stop()
                self.delay_btn.setText("Grab in 5s")
                self.delay_btn.setEnabled(True)
                self._do_grab()
                self.raise_()
                self.activateWindow()
            else:
                self.delay_btn.setText(f"Grabbing in {self._countdown}…")

        timer.timeout.connect(tick)
        self.delay_btn.setText(f"Grabbing in {self._countdown}…")
        timer.start(1000)
        self.showMinimized()

    def _do_grab(self) -> None:
        self.showNormal()
        use_region = self.source_box.currentIndex() == 0 and self.cfg.capture.region
        try:
            frame = grab_once(
                monitor=self.cfg.capture.monitor,
                region=self.cfg.capture.region if use_region else None,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Capture failed", str(exc))
            return
        self._add_shot(frame, "live grab")

    def _load_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Open table screenshots", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if not paths:
            return
        loaded = 0
        for path in paths:
            data = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                continue
            self.shots.append(Shot(frame=img, name=path.rsplit("/", 1)[-1]))
            loaded += 1
        if not loaded:
            QMessageBox.warning(self, "Could not read",
                                "None of those files are readable images.")
            return
        self.index = len(self.shots) - loaded
        self._reanalyse()

    # -- analysis ------------------------------------------------------

    def _detect_cfg(self):
        cfg = self.cfg.detect
        cfg.ink_block_size = self.block_spin.value() | 1
        cfg.ink_offset = self.offset_spin.value()
        cfg.min_card_brightness = self.bright_spin.value()
        return cfg

    def _reanalyse(self) -> None:
        """Recompute candidates for every shot, then recluster."""
        if not self.shots:
            return
        cfg = self._detect_cfg()
        total = 0
        for shot in self.shots:
            shot.ink, _card = preprocess(shot.frame, cfg)
            # Deliberately the wide default height range, not the configured
            # one, so every glyph stays labellable even after the detector's
            # window has been narrowed for a profile.
            base = _component_boxes(shot.ink)
            shot.boxes = drop_merged_parts(base, _merge_horizontal(base))
            total += len(shot.boxes)
        self._recluster()
        self.candidate_label.setText(
            f"{total} candidates in {len(self.shots)} shot(s) → "
            f"{len(self.clusters)} distinct glyphs")
        self._refresh_shot_label()
        self._redraw()
        self._refresh_progress()

    def _recluster(self) -> None:
        """Group every candidate in every shot by appearance."""
        self.clusters = []
        self.box_cluster = {}
        for si, shot in enumerate(self.shots):
            for bi in range(len(shot.boxes)):
                crop = shot.crop(bi)
                if crop is None or crop.size == 0:
                    continue
                best_ci, best_score = None, CLUSTER_THRESHOLD
                for ci, cluster in enumerate(self.clusters):
                    score = glyph_score(crop, cluster.rep)
                    if score > best_score:
                        best_score, best_ci = score, ci
                if best_ci is None:
                    rep = normalise_mask(crop)
                    if rep is None:
                        continue
                    self.clusters.append(GlyphCluster(rep=rep, members=[(si, bi)]))
                    self.box_cluster[(si, bi)] = len(self.clusters) - 1
                else:
                    self.clusters[best_ci].members.append((si, bi))
                    self.box_cluster[(si, bi)] = best_ci

    def _redraw(self) -> None:
        shot = self.shot
        if shot is None:
            return
        display = shot.ink if (self.show_ink.isChecked() and shot.ink is not None) else shot.frame
        self.canvas.set_frame(display)
        sel_cluster = self._selected_cluster_index()
        labels, highlight = [], []
        for bi in range(len(shot.boxes)):
            ci = self.box_cluster.get((self.index, bi))
            cluster = self.clusters[ci] if ci is not None and ci < len(self.clusters) else None
            if cluster is None or cluster.label is None:
                labels.append("")
            elif cluster.label in REJECT_CLASSES:
                labels.append("✗")
            else:
                labels.append(cluster.label)
            highlight.append(ci is not None and ci == sel_cluster)
        self.canvas.set_boxes(shot.boxes, labels, highlight)

    def _selected_cluster_index(self) -> Optional[int]:
        bi = self.canvas.selected
        if bi < 0:
            return None
        return self.box_cluster.get((self.index, bi))

    def _on_box_clicked(self, index: int) -> None:
        ci = self.box_cluster.get((self.index, index))
        self._redraw()
        if ci is None:
            return
        cluster = self.clusters[ci]
        shots_spanned = len({s for s, _ in cluster.members})
        shot = self.shot
        w, h = (shot.boxes[index][2], shot.boxes[index][3]) if shot else (0, 0)
        state = (f"already labelled '{cluster.label}'" if cluster.label
                 else "not labelled yet")
        self.hint.setText(
            f"Selected a {w}×{h}px glyph — {len(cluster.members)} matching "
            f"instance(s) across {shots_spanned} shot(s), {state}. "
            "Press its key to label them all at once.")

    def _on_box_drawn(self, box) -> None:
        shot = self.shot
        if shot is None:
            return
        shot.boxes.append(tuple(int(v) for v in box))
        bi = len(shot.boxes) - 1
        crop = shot.crop(bi)
        rep = normalise_mask(crop) if crop is not None else None
        if rep is None:
            shot.boxes.pop()
            return
        self.clusters.append(GlyphCluster(rep=rep, members=[(self.index, bi)]))
        self.box_cluster[(self.index, bi)] = len(self.clusters) - 1
        self.canvas.selected = bi
        self._redraw()
        self.hint.setText("Custom box drawn — press its rank key to save it.")

    # -- labelling -----------------------------------------------------

    def keyPressEvent(self, event: QKeyEvent) -> None:
        rank = KEY_TO_RANK.get(event.key())
        if rank and self.canvas.selected >= 0:
            self._assign(rank)
            return
        if event.key() == Qt.Key.Key_Left:
            self._step(-1)
            return
        if event.key() == Qt.Key.Key_Right:
            self._step(1)
            return
        super().keyPressEvent(event)

    def _assign(self, rank: str) -> None:
        ci = self._selected_cluster_index()
        if ci is None:
            QMessageBox.information(self, "Nothing selected",
                                    "Click a candidate box first.")
            return
        cluster = self.clusters[ci]

        # Bank a few members, spread across different shots for variety.
        saved, used_shots = 0, set()
        ordered = sorted(cluster.members,
                         key=lambda m: (m[0] in used_shots, m[0]))
        for (si, bi) in ordered:
            if saved >= SAMPLES_PER_LABEL:
                break
            if si in used_shots and saved > 0 and len(used_shots) < len(self.shots):
                continue
            crop = self.shots[si].crop(bi)
            if crop is None or crop.size == 0:
                continue
            if self.store.add(rank, crop) is not None:
                saved += 1
                used_shots.add(si)
        if saved == 0:
            QMessageBox.warning(self, "Too small",
                                "That glyph has too little ink to be a usable template.")
            return

        cluster.label = rank
        self.store.save_meta()
        self._redraw()
        self._refresh_inventory()
        self._refresh_progress()
        self.templates_changed.emit()

        if rank in REJECT_CLASSES:
            self.hint.setText(
                f"Banked {saved} sample(s) as {REJECT_LABELS[rank]} — "
                f"{len(cluster.members)} glyph(s) will be ignored.")
        else:
            missing = self.store.missing_ranks()
            tail = (", ".join(missing) if missing
                    else "nothing. Press S on a suit symbol next, then save the profile.")
            self.hint.setText(
                f"Banked {saved} sample(s) of '{rank}' from {len(cluster.members)} "
                f"instance(s). Still missing: {tail}")

    # -- progress ------------------------------------------------------

    def _refresh_progress(self) -> None:
        have = self.store.summary()
        chips = []
        for r in RANKS:
            n = have.get(r, 0)
            colour = "#4ade80" if n else "#64748b"
            mark = "✓" if n else "·"
            chips.append(f"<span style='color:{colour}'><b>{r}</b>{mark}</span>")
        suits = self.store.reject_total
        suit_colour = "#4ade80" if suits else "#fbbf24"
        chips.append(f"<span style='color:{suit_colour}'><b>suits</b>"
                     f"{'✓' if suits else '·'}</span>")
        unlabelled = sum(1 for c in self.clusters if c.label is None)
        self.progress.setText(
            "&nbsp;&nbsp;".join(chips)
            + f"<br><span style='color:#8ea0b6'>{unlabelled} distinct glyph(s) "
              f"still unlabelled across your shots</span>")

    # -- inventory -----------------------------------------------------

    def _refresh_inventory(self) -> None:
        self.inventory.clear()
        for tpl in self.store.iter_all():
            thumb = cv2.cvtColor(tpl.mask, cv2.COLOR_GRAY2BGR)
            thumb = cv2.resize(thumb, (max(12, tpl.mask.shape[1] * 2),
                                       max(20, tpl.mask.shape[0] * 2)),
                               interpolation=cv2.INTER_NEAREST)
            name = ("✗ " + REJECT_LABELS[tpl.rank].split(" (")[0]
                    if tpl.rank in REJECT_CLASSES else tpl.rank)
            item = QListWidgetItem()
            item.setText(f"{name}   {tpl.size[0]}×{tpl.size[1]}"
                         + ("  (starter)" if tpl.synthetic else ""))
            item.setIcon(QIcon(bgr_to_pixmap(thumb)))
            item.setData(Qt.ItemDataRole.UserRole, tpl)
            self.inventory.addItem(item)

        missing = self.store.missing_ranks()
        if missing:
            self.coverage.setText(
                f"<span style='color:#fbbf24'>{self.store.total} rank templates — "
                f"missing: {', '.join(missing)}</span>")
        else:
            height = int(round(self.store.median_height()))
            rejects = self.store.reject_total
            note = (f"{rejects} reject sample(s) trained."
                    if rejects else
                    "<span style='color:#fbbf24'>No suit rejects yet — press "
                    "<b>S</b> on a suit symbol, or they will be counted as cards."
                    "</span>")
            self.coverage.setText(
                f"<span style='color:#4ade80'>{self.store.total} rank templates — "
                f"all 13 ranks covered.</span><br>{note}<br>"
                f"<span style='color:#8ea0b6'>Glyphs are ~{height}px tall.</span>")

    def _delete_selected(self) -> None:
        for item in self.inventory.selectedItems():
            tpl = item.data(Qt.ItemDataRole.UserRole)
            if tpl is not None:
                self.store.remove(tpl)
        self._refresh_inventory()
        self._refresh_progress()
        self.templates_changed.emit()

    def _generate_synthetic(self) -> None:
        height = 24
        heights = [b[3] for s in self.shots for b in s.boxes]
        if heights:
            height = max(10, min(48, int(np.median(heights))))
        n = self.store.generate_synthetic(height=height)
        self.store.load()
        self._refresh_inventory()
        self._refresh_progress()
        self.templates_changed.emit()
        QMessageBox.information(
            self, "Starter set created",
            f"Rendered {n} synthetic templates at ~{height}px.\n\n"
            "These are generic system fonts — they get you running, but labelling "
            "real glyphs from your table is far more accurate.")

    def _clear_all(self) -> None:
        if QMessageBox.question(self, "Clear all templates?",
                                "This deletes every saved template for this profile."
                                ) != QMessageBox.StandardButton.Yes:
            return
        self.store.clear()
        for c in self.clusters:
            c.label = None
        self._refresh_inventory()
        self._refresh_progress()
        self._redraw()
        self.templates_changed.emit()

    # -- profiles ------------------------------------------------------

    def _refresh_profile_label(self) -> None:
        if self.profile is not None:
            self.profile_label.setText(
                f"Editing profile: <b>{self.profile.describe()}</b> ({self.profile.id})")
        else:
            self.profile_label.setText(
                "<span style='color:#fbbf24'>Not attached to a table profile.</span> "
                "Label the glyphs, then use <i>Save as table profile</i> so this table "
                "is recognised automatically next time.")

    def _save_as_profile(self) -> None:
        if self.store.is_empty:
            QMessageBox.information(self, "Nothing to save",
                                    "Label at least one rank before creating a profile.")
            return
        if not self.shots:
            QMessageBox.information(
                self, "No frame",
                "Grab or open at least one shot of the table — the profile needs a "
                "fingerprint of it in order to recognise the table later.")
            return

        name, ok = QInputDialog.getText(
            self, "Table profile", "Table name:", QLineEdit.EchoMode.Normal,
            self.profile.name if self.profile else "My blackjack table")
        if not ok or not name.strip():
            return
        provider, ok = QInputDialog.getText(
            self, "Table profile",
            "Game provider (optional — e.g. Rainbet, Playtech, Evolution):",
            QLineEdit.EchoMode.Normal, self.profile.provider if self.profile else "")
        if not ok:
            return

        frames = [s.frame for s in self.shots]
        h, w = frames[0].shape[:2]
        scaled = ScaledDetect.from_pixels(self._detect_cfg(), w, h)
        median_h = self.store.median_height()
        if median_h > 0:
            scaled.glyph_h_frac_min = max(0.004, (median_h * 0.72) / h)
            scaled.glyph_h_frac_max = (median_h * 1.32) / h

        # Fingerprint from the whole set, plus a couple of single frames so a
        # table matches even when only one view is available at runtime.
        prints = [fp.compute(frames)]
        for f in frames[:2]:
            prints.append(fp.compute([f]))

        prof = self.profile_store.create(
            name=name.strip(), provider=provider.strip(),
            detect=scaled, fingerprints=prints)

        dest = TemplateStore(prof.template_dir).load()
        for tpl in self.store.iter_all():
            dest.add(tpl.rank, tpl.mask, synthetic=tpl.synthetic)
        dest.save_meta()
        prof.save()

        self.profile = prof
        self.store = dest
        self._refresh_profile_label()
        self._refresh_inventory()
        self.templates_changed.emit()
        QMessageBox.information(
            self, "Profile saved",
            f"Saved '{prof.describe()}' with {dest.total} rank templates and "
            f"{dest.reject_total} rejects.\n\n"
            "The table will be identified and this profile applied automatically "
            "from now on. Export it from Setup → Table profile to share it.")

    # -- verification --------------------------------------------------

    def _test(self) -> None:
        shot = self.shot
        if shot is None:
            return
        if self.store.is_empty:
            QMessageBox.information(self, "No templates",
                                    "Label some glyphs (or generate the starter set) first.")
            return
        detector = CardDetector(self.store, self._detect_cfg())
        result = detector.detect(shot.frame, want_debug=True)
        boxes = [(d.x, d.y, d.w, d.h) for d in result.detections]
        labels = [f"{d.rank} {d.score:.2f}{' R' if d.is_red else ''}"
                  for d in result.detections]
        self.show_ink.setChecked(False)
        self.canvas.set_frame(shot.frame)
        self.canvas.set_boxes(boxes, labels)
        counts: Dict[str, int] = {}
        for d in result.detections:
            counts[d.rank] = counts.get(d.rank, 0) + 1
        summary = ", ".join(f"{k}×{v}" for k, v in sorted(counts.items())) or "nothing"
        self.hint.setText(
            f"Recognised {len(result.detections)} glyphs on this shot in "
            f"{result.elapsed_ms:.0f} ms: {summary}. "
            "Click a box or switch shots to carry on labelling.")
