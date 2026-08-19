"""Table profiles: everything needed to read one provider's cards, bundled.

A profile is the unit that makes the product setup-free. It carries

* the rank templates and the reject templates for that table's card art,
* the detection settings tuned for it, stored as **fractions of the frame**
  rather than pixels so the same profile works whatever size the user's window
  is, and
* one or more fingerprints that identify the table on screen.

Profiles resolve in three tiers: those bundled with the app, those the user has
downloaded or built, and those fetched from a remote registry. A table nobody
has ever seen is the only case that needs work, and once one user's profile is
published every later user gets it for free.
"""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .config import DATA_DIR, DetectConfig
from .fingerprint import (
    MATCH_THRESHOLD, TableFingerprint, best_match, confidence,
)
from .templates import TemplateStore

PROFILE_DIR = DATA_DIR / "profiles"
BUNDLED_DIR = Path(__file__).resolve().parent.parent / "profiles"
CACHE_DIR = DATA_DIR / "registry_cache"

PROFILE_FORMAT = 1


@dataclass
class ScaledDetect:
    """Detection settings expressed relative to the frame, not in pixels.

    A profile trained on a 1080p full-screen table has to keep working when the
    same player runs the game in a 700px browser window. Everything size
    dependent is therefore stored as a fraction and resolved against the live
    frame at load time.
    """

    glyph_h_frac_min: float = 0.012      # rank index height / frame height
    glyph_h_frac_max: float = 0.075
    card_area_frac: float = 0.0015       # min card blob area / frame area
    ink_block_frac: float = 0.030        # adaptive-threshold window / frame height
    ink_offset: int = 12
    min_card_brightness: int = 110
    match_threshold: float = 0.80
    min_card_height_ratio: float = 2.2
    use_colour: bool = True

    def to_dict(self) -> Dict[str, object]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "ScaledDetect":
        out = cls()
        for k in out.__dataclass_fields__:
            if k in raw:
                setattr(out, k, raw[k])
        return out

    @classmethod
    def from_pixels(cls, cfg: DetectConfig, frame_w: int, frame_h: int) -> "ScaledDetect":
        h = max(1, frame_h)
        area = max(1, frame_w * frame_h)
        return cls(
            glyph_h_frac_min=cfg.glyph_min_h / h,
            glyph_h_frac_max=cfg.glyph_max_h / h,
            card_area_frac=cfg.min_card_area / area,
            ink_block_frac=cfg.ink_block_size / h,
            ink_offset=cfg.ink_offset,
            min_card_brightness=cfg.min_card_brightness,
            match_threshold=cfg.match_threshold,
            min_card_height_ratio=cfg.min_card_height_ratio,
            use_colour=cfg.use_colour,
        )

    def apply(self, cfg: DetectConfig, frame_w: int, frame_h: int) -> DetectConfig:
        """Write pixel values for this frame size onto ``cfg``."""
        area = max(1, frame_w * frame_h)
        cfg.glyph_min_h = max(5, int(round(self.glyph_h_frac_min * frame_h)))
        cfg.glyph_max_h = max(cfg.glyph_min_h + 3,
                              int(round(self.glyph_h_frac_max * frame_h)))
        cfg.min_card_area = max(120, int(round(self.card_area_frac * area)))
        block = int(round(self.ink_block_frac * frame_h)) | 1
        cfg.ink_block_size = max(3, min(151, block))
        cfg.ink_offset = int(self.ink_offset)
        cfg.min_card_brightness = int(self.min_card_brightness)
        cfg.match_threshold = float(self.match_threshold)
        cfg.min_card_height_ratio = float(self.min_card_height_ratio)
        cfg.use_colour = bool(self.use_colour)
        return cfg

    def expected_glyph_px(self, frame_h: int) -> float:
        """Rank-index height this profile expects at the given frame height."""
        return (self.glyph_h_frac_min + self.glyph_h_frac_max) / 2.0 * frame_h

    def size_warning(self, frame_h: int) -> Optional[str]:
        """Flag a window so small that recognition will suffer.

        Below roughly ten pixels of ink there is simply not enough signal in a
        rank index to separate a 6 from an 8, whatever the templates say.
        """
        px = self.expected_glyph_px(frame_h)
        if px < 9:
            return (f"The rank indices are only about {px:.0f}px tall at this "
                    "window size — too small to read reliably. Enlarge the game "
                    "window, or retrain a profile at this size.")
        if px < 12:
            return (f"Rank indices are about {px:.0f}px tall; recognition is "
                    "marginal below ~12px. A larger game window will be steadier.")
        return None


@dataclass
class Profile:
    id: str
    name: str
    provider: str = ""
    version: int = 1
    format: int = PROFILE_FORMAT
    source: str = "local"                # local | bundled | registry
    created: float = field(default_factory=time.time)
    fingerprints: List[TableFingerprint] = field(default_factory=list)
    detect: ScaledDetect = field(default_factory=ScaledDetect)
    notes: str = ""
    path: Optional[Path] = None

    # -- template access -------------------------------------------------

    @property
    def template_dir(self) -> Path:
        assert self.path is not None, "profile has no directory"
        return self.path / "templates"

    def load_templates(self) -> TemplateStore:
        return TemplateStore(self.template_dir).load()

    # -- serialisation ---------------------------------------------------

    def to_dict(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "provider": self.provider,
            "version": self.version,
            "format": self.format,
            "created": self.created,
            "notes": self.notes,
            "detect": self.detect.to_dict(),
            "fingerprints": [f.to_dict() for f in self.fingerprints],
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object], path: Optional[Path] = None,
                  source: str = "local") -> "Profile":
        return cls(
            id=str(raw.get("id") or (path.name if path else "unknown")),
            name=str(raw.get("name", raw.get("id", "Unnamed table"))),
            provider=str(raw.get("provider", "")),
            version=int(raw.get("version", 1)),
            format=int(raw.get("format", PROFILE_FORMAT)),
            source=source,
            created=float(raw.get("created", time.time())),
            notes=str(raw.get("notes", "")),
            detect=ScaledDetect.from_dict(raw.get("detect", {})),  # type: ignore[arg-type]
            fingerprints=[TableFingerprint.from_dict(f)
                          for f in raw.get("fingerprints", [])],  # type: ignore[union-attr]
            path=path,
        )

    def save(self) -> None:
        assert self.path is not None
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "profile.json").write_text(
            json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    # -- summary ---------------------------------------------------------

    def describe(self) -> str:
        bits = [self.name]
        if self.provider:
            bits.append(f"({self.provider})")
        return " ".join(bits)


def slugify(text: str) -> str:
    keep = [c.lower() if c.isalnum() else "-" for c in text.strip()]
    slug = "".join(keep)
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug.strip("-") or "table"


class ProfileStore:
    """Profiles on disk: the bundled set plus whatever the user has locally."""

    def __init__(self, user_dir: Path = PROFILE_DIR,
                 bundled_dir: Path = BUNDLED_DIR) -> None:
        self.user_dir = Path(user_dir)
        self.bundled_dir = Path(bundled_dir)
        self.profiles: Dict[str, Profile] = {}

    def load(self) -> "ProfileStore":
        self.profiles = {}
        # Bundled first so a user copy of the same id wins.
        for base, source in ((self.bundled_dir, "bundled"), (self.user_dir, "local")):
            if not base.is_dir():
                continue
            for child in sorted(base.iterdir()):
                prof = self._read(child, source)
                if prof is not None:
                    self.profiles[prof.id] = prof
        return self

    @staticmethod
    def _read(directory: Path, source: str) -> Optional[Profile]:
        meta = directory / "profile.json"
        if not directory.is_dir() or not meta.exists():
            return None
        try:
            raw = json.loads(meta.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        return Profile.from_dict(raw, path=directory, source=source)

    # -- queries ---------------------------------------------------------

    def get(self, profile_id: str) -> Optional[Profile]:
        return self.profiles.get(profile_id)

    def list(self) -> List[Profile]:
        return sorted(self.profiles.values(), key=lambda p: p.name.lower())

    def identify(self, probe: TableFingerprint
                 ) -> Tuple[Optional[Profile], float, float]:
        """Best profile for a live fingerprint: ``(profile, distance, confidence)``."""
        best: Tuple[Optional[Profile], float] = (None, 1.0)
        for prof in self.profiles.values():
            if not prof.fingerprints:
                continue
            hit = best_match(probe, prof.fingerprints)
            if hit and hit[1] < best[1]:
                best = (prof, hit[1])
        prof, dist = best
        if prof is None or dist > MATCH_THRESHOLD:
            return None, dist, confidence(dist)
        return prof, dist, confidence(dist)

    # -- mutation --------------------------------------------------------

    def create(self, name: str, provider: str = "",
               detect: Optional[ScaledDetect] = None,
               fingerprints: Optional[Sequence[TableFingerprint]] = None,
               profile_id: Optional[str] = None) -> Profile:
        pid = profile_id or slugify(f"{provider}-{name}" if provider else name)
        base = pid
        n = 2
        while pid in self.profiles:
            pid = f"{base}-{n}"
            n += 1
        path = self.user_dir / pid
        (path / "templates").mkdir(parents=True, exist_ok=True)
        prof = Profile(id=pid, name=name, provider=provider, source="local",
                       detect=detect or ScaledDetect(),
                       fingerprints=list(fingerprints or []), path=path)
        prof.save()
        self.profiles[pid] = prof
        return prof

    def delete(self, profile_id: str) -> bool:
        prof = self.profiles.get(profile_id)
        if prof is None or prof.source == "bundled" or prof.path is None:
            return False
        shutil.rmtree(prof.path, ignore_errors=True)
        self.profiles.pop(profile_id, None)
        return True

    def add_fingerprint(self, profile_id: str, fp: TableFingerprint,
                        max_kept: int = 6) -> bool:
        """Teach an existing profile another view of the same table."""
        prof = self.profiles.get(profile_id)
        if prof is None or prof.path is None:
            return False
        if prof.source == "bundled":
            prof = self._fork_to_user(prof)
        prof.fingerprints.append(fp)
        if len(prof.fingerprints) > max_kept:
            prof.fingerprints = prof.fingerprints[-max_kept:]
        prof.version += 1
        prof.save()
        return True

    def _fork_to_user(self, prof: Profile) -> Profile:
        """Copy a bundled profile into the user directory so it can be edited."""
        dest = self.user_dir / prof.id
        if not dest.exists() and prof.path is not None:
            shutil.copytree(prof.path, dest)
        forked = Profile.from_dict(prof.to_dict(), path=dest, source="local")
        self.profiles[forked.id] = forked
        return forked

    # -- transport -------------------------------------------------------

    def export(self, profile_id: str, dest_zip: Path) -> Optional[Path]:
        prof = self.profiles.get(profile_id)
        if prof is None or prof.path is None:
            return None
        dest_zip = Path(dest_zip)
        dest_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for file in sorted(prof.path.rglob("*")):
                if file.is_file():
                    zf.write(file, file.relative_to(prof.path).as_posix())
        return dest_zip

    def import_zip(self, src_zip: Path, overwrite: bool = False) -> Optional[Profile]:
        src_zip = Path(src_zip)
        if not src_zip.exists():
            return None
        with zipfile.ZipFile(src_zip) as zf:
            names = zf.namelist()
            if "profile.json" not in names:
                return None
            if any(n.startswith(("/", "\\")) or ".." in Path(n).parts for n in names):
                return None      # refuse path traversal in an untrusted archive
            raw = json.loads(zf.read("profile.json").decode("utf-8"))
            pid = str(raw.get("id") or src_zip.stem)
            dest = self.user_dir / pid
            if dest.exists():
                if not overwrite:
                    pid = f"{pid}-imported"
                    dest = self.user_dir / pid
                    raw["id"] = pid
                else:
                    shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir(parents=True, exist_ok=True)
            zf.extractall(dest)
        (dest / "profile.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
        prof = self._read(dest, "local")
        if prof is not None:
            self.profiles[prof.id] = prof
        return prof


class RemoteRegistry:
    """Read-only client for a hosted profile registry.

    Deliberately thin and dependency-free: the server contract is an index at
    ``{base}/index.json`` listing profiles with their fingerprints, and a zip at
    the ``url`` each entry names. Everything degrades to local-only if the
    registry is unset or unreachable.
    """

    def __init__(self, base_url: str = "", cache_dir: Path = CACHE_DIR,
                 timeout: float = 8.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    def _get(self, url: str) -> Optional[bytes]:
        import urllib.error
        import urllib.request
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "card-counter/1.0"})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if resp.status != 200:
                    return None
                return resp.read()
        except (urllib.error.URLError, OSError, ValueError):
            return None

    def fetch_index(self, max_age: float = 3600.0) -> Optional[List[Dict[str, object]]]:
        if not self.enabled:
            return None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached = self.cache_dir / "index.json"
        if cached.exists() and time.time() - cached.stat().st_mtime < max_age:
            try:
                return json.loads(cached.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                pass
        blob = self._get(f"{self.base_url}/index.json")
        if blob is None:
            if cached.exists():   # stale beats nothing when offline
                try:
                    return json.loads(cached.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    return None
            return None
        try:
            data = json.loads(blob.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
        entries = data.get("profiles", data) if isinstance(data, dict) else data
        if not isinstance(entries, list):
            return None
        try:
            cached.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        except OSError:
            pass
        return entries

    def match_index(self, probe: TableFingerprint
                    ) -> Optional[Tuple[Dict[str, object], float]]:
        """Closest registry entry to a live fingerprint, without downloading."""
        entries = self.fetch_index()
        if not entries:
            return None
        best: Optional[Tuple[Dict[str, object], float]] = None
        for entry in entries:
            fps = []
            for raw in entry.get("fingerprints", []):  # type: ignore[union-attr]
                try:
                    fps.append(TableFingerprint.from_dict(raw))
                except (KeyError, ValueError, TypeError):
                    continue
            hit = best_match(probe, fps)
            if hit and (best is None or hit[1] < best[1]):
                best = (entry, hit[1])
        if best is None or best[1] > MATCH_THRESHOLD:
            return None
        return best

    def download(self, entry: Dict[str, object], store: ProfileStore
                 ) -> Optional[Profile]:
        url = str(entry.get("url", ""))
        if not url:
            return None
        if not url.startswith(("http://", "https://")):
            url = f"{self.base_url}/{url.lstrip('/')}"
        blob = self._get(url)
        if blob is None:
            return None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_dir / f"{entry.get('id', 'profile')}.zip"
        try:
            tmp.write_bytes(blob)
            prof = store.import_zip(tmp, overwrite=True)
        finally:
            tmp.unlink(missing_ok=True)
        if prof is not None:
            prof.source = "registry"
        return prof


STARTER_ID = "generic-cards"


def ensure_starter_profile(store: ProfileStore) -> Optional[Profile]:
    """Guarantee there is always something to recognise cards with.

    A fresh install must count from the first hand -- nobody buying this is
    going to sit through a labelling session before seeing it work. So a
    generic profile is generated on first run from system fonts, covering all
    thirteen ranks plus the four suits as rejects.

    It carries no fingerprints, so it never wins table identification on its
    own; it is only ever used as the fallback when no real profile matches.
    Clean digital card art -- which is most online blackjack -- reads correctly
    from it. Training then becomes an accuracy upgrade rather than a
    prerequisite.
    """
    existing = store.get(STARTER_ID)
    if existing is not None:
        if not TemplateStore(existing.template_dir).load().is_empty:
            return existing
        store.delete(STARTER_ID)

    prof = store.create(name="Generic cards", provider="built-in",
                        profile_id=STARTER_ID)
    ts = TemplateStore(prof.template_dir).load()
    try:
        ts.generate_synthetic(height=24)
    except Exception:
        # Font rendering is the only thing that can fail here; a starter set is
        # a convenience, never a reason to refuse to start.
        store.delete(STARTER_ID)
        return None
    ts.load()
    if ts.is_empty:
        store.delete(STARTER_ID)
        return None
    prof.notes = ("Generated from system fonts on first run. Works on clean "
                  "digital card art; train a profile for anything unusual.")
    # Generic templates are approximations of whatever font the table actually
    # uses, so they score lower than trained ones and need a looser bar. 0.74
    # was measured as the point where three unrelated card styles all read at
    # 100% with no phantom cards; 0.78 starts dropping cards, 0.70 starts
    # inventing them. Trained profiles keep the stricter global default.
    prof.detect = ScaledDetect(match_threshold=0.74)
    prof.save()
    return prof


def migrate_legacy_templates(store: ProfileStore,
                             legacy_dir: Path = DATA_DIR / "templates") -> Optional[Profile]:
    """Fold a pre-profile ``data/templates/<name>`` set into a real profile."""
    legacy_dir = Path(legacy_dir)
    if not legacy_dir.is_dir():
        return None
    for child in sorted(legacy_dir.iterdir()):
        if not child.is_dir():
            continue
        ts = TemplateStore(child).load()
        if ts.is_empty:
            continue
        pid = f"legacy-{slugify(child.name)}"
        if pid in store.profiles:
            continue
        prof = store.create(name=f"Imported: {child.name}", profile_id=pid)
        for item in child.iterdir():
            dest = prof.template_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)
        prof.notes = "Migrated from the pre-profile template folder."
        prof.save()
        return prof
    return None
