"""Rank-glyph template storage, synthetic bootstrap, and scale calibration.

Templates are stored as **binary ink masks** (255 = ink, 0 = card background) so
that a red heart-suit '7' and a black spade '7' produce the same template. Each
rank owns a directory of samples; more samples means more robustness to
antialiasing and to the several glyph shapes a site may use.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .counting import RANKS

# Directory-safe name per rank (all current ranks are already safe).
RANK_DIRS: Dict[str, str] = {r: r for r in RANKS}

# Classes meaning "this is not a rank index". The suit glyph under the rank is
# the biggest source of phantom cards: it sits on the card itself, so no capture
# region or height window excludes it, and a club or diamond correlates about
# 0.82 with a '4'. Teaching the matcher what a suit looks like is the only
# reliable way to reject it.
SUIT_CLASS = "_suit"
JUNK_CLASS = "_junk"
REJECT_CLASSES: List[str] = [SUIT_CLASS, JUNK_CLASS]

REJECT_LABELS: Dict[str, str] = {
    SUIT_CLASS: "suit pip (not a rank)",
    JUNK_CLASS: "other clutter (not a rank)",
}

# Unicode suit glyphs used when generating the synthetic reject set.
SUIT_CHARS = ["♠", "♥", "♦", "♣"]

DEFAULT_GLYPH_HEIGHT = 24

# Border of empty pixels kept around every stored template. Candidates must be
# padded by the same amount before comparison; see detection.glyph_score.
TEMPLATE_PAD = 1


@dataclass
class Template:
    rank: str
    mask: np.ndarray           # uint8, 0/255
    path: Optional[Path] = None
    synthetic: bool = False

    @property
    def size(self) -> Tuple[int, int]:
        h, w = self.mask.shape[:2]
        return w, h


def imread_unicode(path: Path, flags: int = cv2.IMREAD_GRAYSCALE) -> Optional[np.ndarray]:
    """cv2.imread that survives non-ASCII paths on Windows."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite_unicode(path: Path, img: np.ndarray) -> bool:
    ext = path.suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))
    return True


def normalise_mask(mask: np.ndarray, pad: int = TEMPLATE_PAD) -> Optional[np.ndarray]:
    """Binarise, crop to the ink bounding box, and pad by a pixel."""
    if mask is None or mask.size == 0:
        return None
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    binary = (mask > 127).astype(np.uint8) * 255
    ys, xs = np.nonzero(binary)
    if ys.size == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = binary[y0:y1, x0:x1]
    if pad:
        crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad,
                                  cv2.BORDER_CONSTANT, value=0)
    return crop


class TemplateStore:
    """Loads/saves the rank templates for one profile."""

    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)
        self.templates: Dict[str, List[Template]] = {r: [] for r in RANKS}
        # Negative examples: a candidate matching one of these better than any
        # rank is thrown away instead of counted.
        self.rejects: Dict[str, List[Template]] = {c: [] for c in REJECT_CLASSES}
        self.meta: Dict[str, object] = {}

    def _bucket(self, name: str) -> Dict[str, List[Template]]:
        return self.rejects if name in REJECT_CLASSES else self.templates

    # -- disk ----------------------------------------------------------

    def load(self) -> "TemplateStore":
        self.templates = {r: [] for r in RANKS}
        self.rejects = {c: [] for c in REJECT_CLASSES}
        meta_path = self.dir / "meta.json"
        if meta_path.exists():
            try:
                self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self.meta = {}
        synthetic_names = set(self.meta.get("synthetic_files", []))  # type: ignore[arg-type]
        for name in list(RANKS) + REJECT_CLASSES:
            sub = self.dir / RANK_DIRS.get(name, name)
            if not sub.is_dir():
                continue
            for png in sorted(sub.glob("*.png")):
                img = imread_unicode(png)
                norm = normalise_mask(img) if img is not None else None
                if norm is None:
                    continue
                self._bucket(name)[name].append(
                    Template(rank=name, mask=norm, path=png,
                             synthetic=png.name in synthetic_names)
                )
        return self

    def save_meta(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "meta.json").write_text(
            json.dumps(self.meta, indent=2), encoding="utf-8")

    def add(self, rank: str, mask: np.ndarray, synthetic: bool = False) -> Optional[Template]:
        """Store a new sample for a rank or a reject class."""
        bucket = self._bucket(rank)
        if rank not in bucket:
            raise KeyError(rank)
        norm = normalise_mask(mask)
        if norm is None or norm.shape[0] < 5 or norm.shape[1] < 3:
            return None
        rank_dir = self.dir / RANK_DIRS.get(rank, rank)
        rank_dir.mkdir(parents=True, exist_ok=True)
        idx = 0
        while (rank_dir / f"{idx:02d}.png").exists():
            idx += 1
        path = rank_dir / f"{idx:02d}.png"
        if not imwrite_unicode(path, norm):
            return None
        tpl = Template(rank=rank, mask=norm, path=path, synthetic=synthetic)
        bucket[rank].append(tpl)
        if synthetic:
            names = set(self.meta.get("synthetic_files", []))  # type: ignore[arg-type]
            names.add(path.name)
            self.meta["synthetic_files"] = sorted(names)
        return tpl

    def remove(self, tpl: Template) -> None:
        if tpl.path and tpl.path.exists():
            try:
                tpl.path.unlink()
            except OSError:
                pass
        lst = self._bucket(tpl.rank).get(tpl.rank, [])
        if tpl in lst:
            lst.remove(tpl)

    def clear(self, rank: Optional[str] = None) -> None:
        names = [rank] if rank else list(RANKS) + REJECT_CLASSES
        for r in names:
            sub = self.dir / RANK_DIRS.get(r, r)
            if sub.is_dir():
                shutil.rmtree(sub, ignore_errors=True)
            self._bucket(r)[r] = []
        if rank is None:
            self.meta.pop("synthetic_files", None)
            self.save_meta()

    # -- inspection ----------------------------------------------------

    @property
    def is_empty(self) -> bool:
        """True when no *rank* templates exist; rejects alone count nothing."""
        return not any(self.templates.values())

    @property
    def total(self) -> int:
        return sum(len(v) for v in self.templates.values())

    @property
    def reject_total(self) -> int:
        return sum(len(v) for v in self.rejects.values())

    def missing_ranks(self) -> List[str]:
        return [r for r in RANKS if not self.templates[r]]

    def all_synthetic(self) -> bool:
        items = [t for v in self.templates.values() for t in v]
        return bool(items) and all(t.synthetic for t in items)

    def summary(self) -> Dict[str, int]:
        out = {r: len(v) for r, v in self.templates.items()}
        out.update({c: len(v) for c, v in self.rejects.items()})
        return out

    def median_height(self) -> float:
        """Median ink height of the *rank* templates (drives the height gate)."""
        heights = [t.mask.shape[0] for v in self.templates.values() for t in v]
        return float(np.median(heights)) if heights else float(DEFAULT_GLYPH_HEIGHT)

    def iter_templates(self):
        for rank in RANKS:
            for tpl in self.templates[rank]:
                yield tpl

    def iter_rejects(self):
        for cls in REJECT_CLASSES:
            for tpl in self.rejects[cls]:
                yield tpl

    def iter_all(self):
        yield from self.iter_templates()
        yield from self.iter_rejects()

    # -- synthetic bootstrap -------------------------------------------

    def generate_synthetic(self, height: int = DEFAULT_GLYPH_HEIGHT,
                           fonts: Optional[Sequence[str]] = None) -> int:
        """Render ranks in a handful of system fonts as a starting template set.

        Good enough for clean digital card art; real tables should be trained.
        Returns the number of templates written.
        """
        from PIL import Image, ImageDraw, ImageFont  # local: only needed here

        font_paths = list(fonts) if fonts else _candidate_fonts()
        if not font_paths:
            font_paths = [None]  # PIL default bitmap font

        written = 0
        for rank in RANKS:
            # '10' is the awkward one: some decks render it as 'T'.
            texts = ["10", "T"] if rank == "10" else [rank]
            for font_path in font_paths:
                for text in texts:
                    mask = _render_glyph(Image, ImageDraw, ImageFont,
                                         text, font_path, height)
                    if mask is None:
                        continue
                    if self.add(rank, mask, synthetic=True) is not None:
                        written += 1

        # Suit glyphs go in as rejects so the pip under the rank is not read as
        # a card. A symbol font is required; skip quietly if none is installed.
        suit_fonts = [p for p in ("C:/Windows/Fonts/seguisym.ttf",
                                  "C:/Windows/Fonts/arial.ttf",
                                  "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
                      if Path(p).exists()]
        for font_path in suit_fonts[:2]:
            for char in SUIT_CHARS:
                mask = _render_glyph(Image, ImageDraw, ImageFont, char,
                                     font_path, max(6, int(height * 0.85)))
                if mask is None:
                    continue
                if self.add(SUIT_CLASS, mask, synthetic=True) is not None:
                    written += 1

        removed = self.deduplicate()
        self.meta["generated_height"] = height
        self.meta["source"] = "synthetic"
        self.save_meta()
        return written - removed

    def deduplicate(self, similarity: float = 0.97) -> int:
        """Drop templates that are near-copies of one already kept.

        Different fonts render many glyphs almost identically once reduced to a
        binary mask, and every duplicate costs matching time on every frame for
        no added coverage. Returns how many were removed.
        """
        from .detection import glyph_score   # local: avoids an import cycle

        removed = 0
        for bucket in (self.templates, self.rejects):
            for name, items in bucket.items():
                kept: List[Template] = []
                for tpl in items:
                    if any(glyph_score(tpl.mask, k.mask) >= similarity
                           for k in kept):
                        if tpl.path and tpl.path.exists():
                            try:
                                tpl.path.unlink()
                            except OSError:
                                pass
                        removed += 1
                        continue
                    kept.append(tpl)
                bucket[name] = kept
        return removed


def _candidate_fonts() -> List[str]:
    """Common, visually distinct system fonts that exist on most Windows boxes."""
    roots = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts"),
             Path("/System/Library/Fonts")]
    wanted = ["arialbd.ttf", "arial.ttf", "seguisb.ttf", "calibrib.ttf",
              "timesbd.ttf", "verdanab.ttf", "tahomabd.ttf",
              "DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Helvetica.ttc"]
    found: List[str] = []
    for root in roots:
        if not root.is_dir():
            continue
        for name in wanted:
            p = root / name
            if p.exists():
                found.append(str(p))
    return found[:5]


def _render_glyph(Image, ImageDraw, ImageFont, text: str,
                  font_path: Optional[str], height: int) -> Optional[np.ndarray]:
    """Draw ``text`` filling roughly ``height`` pixels; return a binary ink mask."""
    try:
        size = max(8, int(height * 1.35))
        font = ImageFont.truetype(font_path, size) if font_path else ImageFont.load_default()
    except OSError:
        return None
    canvas = Image.new("L", (size * 4, size * 3), 0)
    draw = ImageDraw.Draw(canvas)
    draw.text((size, size // 2), text, fill=255, font=font)
    arr = np.array(canvas)
    norm = normalise_mask(arr, pad=0)
    if norm is None:
        return None
    # Rescale so the glyph is exactly the requested height.
    h, w = norm.shape
    if h != height:
        scale = height / float(h)
        new_w = max(3, int(round(w * scale)))
        norm = cv2.resize(norm, (new_w, height), interpolation=cv2.INTER_AREA)
        norm = (norm > 100).astype(np.uint8) * 255
    return norm


def scaled_variants(mask: np.ndarray, scales: Sequence[float]) -> List[Tuple[float, np.ndarray]]:
    """Resize a template mask to each scale, skipping degenerate results."""
    out: List[Tuple[float, np.ndarray]] = []
    h, w = mask.shape[:2]
    for s in scales:
        if abs(s - 1.0) < 1e-3:
            out.append((1.0, mask))
            continue
        nw, nh = int(round(w * s)), int(round(h * s))
        if nw < 3 or nh < 5 or nw > 400 or nh > 400:
            continue
        interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(mask, (nw, nh), interpolation=interp)
        out.append((s, (resized > 100).astype(np.uint8) * 255))
    return out
