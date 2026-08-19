"""Persistent application settings (JSON on disk, dataclasses in memory)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = APP_DIR / "data"
TEMPLATE_DIR = DATA_DIR / "templates"
CONFIG_PATH = DATA_DIR / "settings.json"


@dataclass
class CaptureConfig:
    """Which pixels to watch and how often."""

    source: str = "screen"               # "screen" (online table) or "camera" (real cards)
    monitor: int = 1                     # mss monitor index; 0 = all monitors
    region: Optional[List[int]] = None   # [left, top, width, height] in screen coords
    camera_index: int = 0                # which webcam, when source is "camera"
    fps: float = 6.0
    downscale: float = 1.0               # 1.0 = native; >1 shrinks before detection

    @property
    def is_camera(self) -> bool:
        return self.source == "camera"


@dataclass
class DetectConfig:
    """Knobs for the rank-glyph template matcher.

    Two thresholds, because they answer different questions. match_threshold
    governs hunting for glyphs on an open screen, where a bad match invents a
    card out of nothing. rank_threshold governs naming the rank inside a
    rectangle already established to be a card, where the worst case is only
    the wrong rank, so it can afford to be far lower. On real captures the
    correct rank is always top-1 and never scores under 0.75; using the
    whole-screen value here silently dropped legitimate cards.

    The colour rules describe a playing card: a white face carrying red or
    black print. Both halves matter. Brightness alone passes pale coloured
    buttons, so saturation is tested too, and red is never tested for darkness,
    because a saturated red pip has an HSV value of 255 and a darkness test
    throws away every heart and diamond on the table.
    """

    match_threshold: float = 0.80        # whole-screen glyph search (legacy path)
    rank_threshold: float = 0.60         # naming the rank inside a known card
    scales: List[float] = field(default_factory=lambda: [1.0])
    multi_scale: bool = False
    scale_min: float = 0.75
    scale_max: float = 1.35
    scale_steps: int = 7
    ink_block_size: int = 25             # adaptive-threshold window (odd)
    ink_offset: int = 12                 # adaptive-threshold bias
    min_card_brightness: int = 110       # a card face is at least this bright
    max_card_saturation: int = 60        # ...and unsaturated: white, not just light
    ink_max_value: int = 200             # black print is darker than this
    min_card_white_fraction: float = 0.50   # a card face is mostly white
    min_card_print_fraction: float = 0.010  # ...and carries this much print
    # Demanding a suit pip under the rank keeps interface lettering out of the
    # count, since text runs across the screen while a card index runs down it.
    # Only sound on filmed tables: real cards always print rank above suit,
    # while digital card art does as it pleases. One online table centres the
    # rank with no pip beneath, and requiring one took a five-card frame to none.
    require_suit_pip: bool = False
    min_card_area: int = 1500            # light blobs smaller than this are not cards
    min_card_height_ratio: float = 2.2   # a card is at least this many glyph-heights tall
    index_top_fraction: float = 0.0      # >0: rank index must sit in the top N of the card
    glyph_min_h: int = 6                 # rank-index height window, in pixels
    glyph_max_h: int = 70
    nms_overlap: float = 0.35
    use_colour: bool = True              # sample glyph colour to tag red/black
    restrict_to_card_mask: bool = True


@dataclass
class TrackConfig:
    """Temporal filtering: how a detection becomes a counted card.

    Ending a round retires seat positions rather than forgetting them, so a card
    lost for a frame or two is recognised as the same card and not counted
    twice. retire_cooldown bounds that: long enough to survive a dropped frame,
    short enough that the next deal may reuse a seat with the same rank.
    """

    min_hits: int = 3                    # consecutive frames before a card counts
    max_misses: int = 8                  # frames a track survives without a match
    match_radius: int = 26               # px between frames to be the same card
    empty_frames_to_reset_round: int = 2  # empty frames that end the round
    drop_frames_to_reset_round: int = 2   # a shrinking table means a new deal
    forget_after_empty_frames: int = 2    # after this, freed seats forget their cards
    retire_cooldown: int = 3              # frames a freed seat keeps its memory


@dataclass
class GameConfig:
    """Rules and bankroll settings that drive advice.

    table_kind is "live" for a real table filmed by a camera: a live-dealer
    stream, or a physical table through a webcam. Those deal from a real shoe,
    so counting means something, and the cards are read through occlusion and
    motion. "digital" is an RNG game drawing card art, easier to read but
    reshuffled every hand, so a count carries no information at all.
    """

    table_kind: str = "live"             # live | digital
    decks: float = 6.0
    penetration_warn: float = 0.75       # flag when this fraction of the shoe is dealt
    dealer_hits_soft_17: bool = False
    double_after_split: bool = True
    surrender_allowed: bool = True
    unit_size: float = 25.0
    min_units: int = 1
    max_units: int = 12
    spread_start_tc: float = 1.0
    units_per_tc: float = 2.0
    wong_out_below: Optional[float] = None
    base_edge_pct: float = -0.5
    edge_per_tc_pct: float = 0.5
    true_count_rounding: str = "quarter"  # exact | quarter | half | floor

    @property
    def is_filmed(self) -> bool:
        return self.table_kind == "live"


@dataclass
class UIConfig:
    overlay_enabled: bool = True
    overlay_pos: Optional[List[int]] = None
    overlay_opacity: float = 0.88
    overlay_scale: float = 1.0
    overlay_click_through: bool = False
    show_debug_view: bool = False
    theme_accent: str = "#4ade80"


@dataclass
class ReaderConfig:
    """How the screen is read: local template matching, or Gemini.

    "templates" is the local card-first pipeline: find the cards, read the rank
    inside each. Free, offline, and measured 27/27 on real captures. "gemini"
    asks a model instead, kept as an alternative, but it costs money, needs a
    network and is slower.
    """

    mode: str = "templates"              # templates | gemini
    api_key: str = ""                    # blank falls back to GEMINI_API_KEY
    model: str = "gemini-2.5-flash"
    max_width: int = 1024                # frame is downscaled before upload
    sensitivity: float = 0.004           # picture change worth another look
    min_interval: float = 0.6            # never read more often than this
    max_interval: float = 12.0           # read at least this often regardless
    price_per_m_input: float = 0.30      # rough pricing, for the cost estimate
    price_per_m_output: float = 2.50


@dataclass
class ProfileConfig:
    """How table profiles are chosen."""

    active: Optional[str] = None         # profile id; None means auto-identify
    auto_identify: bool = True
    auto_apply_confident: bool = True    # apply without asking on a strong match
    registry_url: str = ""               # hosted profile registry, blank = local only
    identify_frames: int = 10            # frames blended into a fingerprint
    reidentify_on_region_change: bool = True


@dataclass
class AppConfig:
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    detect: DetectConfig = field(default_factory=DetectConfig)
    track: TrackConfig = field(default_factory=TrackConfig)
    game: GameConfig = field(default_factory=GameConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    profiles: ProfileConfig = field(default_factory=ProfileConfig)
    reader: ReaderConfig = field(default_factory=ReaderConfig)
    template_profile: str = "default"    # legacy path, kept for migration

    # -- persistence ---------------------------------------------------

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "AppConfig":
        cfg = cls()
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                _merge_into(cfg, raw)
            except (json.JSONDecodeError, OSError, TypeError, ValueError):
                # A corrupt settings file should never stop the app booting.
                pass
        return cfg

    def save(self, path: Path = CONFIG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    def template_dir(self) -> Path:
        return TEMPLATE_DIR / self.template_profile


def _merge_into(obj: Any, raw: Dict[str, Any]) -> None:
    """Apply a loaded dict onto a dataclass, ignoring unknown/renamed keys."""
    known = {f.name: f for f in fields(obj)}
    for key, value in raw.items():
        if key not in known:
            continue
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge_into(current, value)
        else:
            setattr(obj, key, value)
