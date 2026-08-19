"""Read the blackjack table with Gemini.

The model is asked for the *whole table state* -- which hands exist and which
ranks are in each -- not "what changed". Deciding what is new is left to
``table_state.RoundBook``, which diffs successive readings. That split matters:
the model is good at saying what is on screen and bad at remembering what it
said last time, so it is never asked to.

It is also not called per frame. A blackjack table is static between deals, so
the engine watches for the picture to change and settle, then takes one look.
That is a handful of calls per round instead of several per second, which is
the difference between pennies and pounds per hour of play.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .table_state import TableState, state_from_payload

DEFAULT_MODEL = "gemini-2.5-flash"

# Ranks the model may return, plus "?" for a card it cannot read.
_RANK_ENUM = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "?"]

RESPONSE_SCHEMA: Dict[str, object] = {
    "type": "object",
    "properties": {
        "hands": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "who": {"type": "string", "enum": ["dealer", "player"]},
                    "seat": {"type": "integer"},
                    "cards": {
                        "type": "array",
                        "items": {"type": "string", "enum": _RANK_ENUM},
                    },
                },
                "required": ["who", "cards"],
            },
        },
    },
    "required": ["hands"],
}

PROMPT = """You are reading a screenshot of an online blackjack table.

Report ONLY the playing cards that are physically dealt on the table, grouped
into hands, left to right.

Rules:
- The dealer's hand is who="dealer". Each player position is who="player" with
  seat numbered 1, 2, 3... left to right.
- List each hand's cards in the order they appear, left to right.
- Use the rank only: A, 2, 3, 4, 5, 6, 7, 8, 9, 10, J, Q, K. Suits do not matter.
- A face-down card (a card back, no rank visible) is "?" — include it in the
  hand so later cards keep their position.
- If there are no cards dealt at all, return an empty hands array.

Do NOT report as cards any of the following, which are not playing cards:
- hand total badges (small coloured pills showing a number such as 18 or 21,
  usually beside or under a hand)
- bet amounts, chip denominations, balances, currency values
- payout text such as "BLACKJACK PAYS 3 TO 2" or "INSURANCE PAYS 2 TO 1"
- buttons, menus, seat numbers, player names, timers, or any interface text
- the undealt deck or shoe

If you are unsure whether something is a dealt card, leave it out."""


@dataclass
class ReadResult:
    state: TableState
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str = ""
    raw: str = ""


def looks_rate_limited(message: str) -> bool:
    text = message.lower()
    return ("429" in text or "resource_exhausted" in text
            or "rate limit" in text or "quota" in text)


@dataclass
class ReaderStats:
    calls: int = 0
    failures: int = 0
    rate_limited: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_ms: float = 0.0
    last_error: str = ""

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.calls if self.calls else 0.0

    def estimated_cost(self, per_m_in: float = 0.30, per_m_out: float = 2.50) -> float:
        """Rough spend so far. Rates are editable in settings; verify current
        pricing rather than trusting these defaults."""
        return (self.input_tokens / 1e6 * per_m_in
                + self.output_tokens / 1e6 * per_m_out)


class GeminiTableReader:
    """Thin, synchronous wrapper. One call in, one TableState out."""

    def __init__(self, api_key: str = "", model: str = DEFAULT_MODEL,
                 max_width: int = 1024, timeout: float = 20.0) -> None:
        self.api_key = api_key
        self.model = model or DEFAULT_MODEL
        # Downscaling before upload cuts tokens and latency; ranks stay
        # legible far below native resolution.
        self.max_width = max_width
        self.timeout = timeout
        self.stats = ReaderStats()
        self._client = None
        self._client_key = None
        # Free tiers allow a handful of requests a minute and a round can ask
        # for more, so back off after a 429 and hold the pending change rather
        # than hammering the endpoint and failing every call.
        self._cooldown_until = 0.0
        self._consecutive_limits = 0

    # -- rate limiting ----------------------------------------------------

    def cooldown_remaining(self) -> float:
        return max(0.0, self._cooldown_until - time.time())

    @property
    def cooling_down(self) -> bool:
        return self.cooldown_remaining() > 0

    def _note_rate_limit(self) -> None:
        self._consecutive_limits += 1
        self.stats.rate_limited += 1
        # 4s, 8s, 16s ... capped at a minute.
        backoff = min(60.0, 2.0 ** (self._consecutive_limits + 1))
        self._cooldown_until = time.time() + backoff

    def _note_success(self) -> None:
        self._consecutive_limits = 0
        self._cooldown_until = 0.0

    # -- availability ---------------------------------------------------

    @staticmethod
    def sdk_available() -> bool:
        import importlib.util
        return importlib.util.find_spec("google.genai") is not None

    @property
    def ready(self) -> bool:
        return bool(self.api_key) and self.sdk_available()

    def unavailable_reason(self) -> str:
        if not self.sdk_available():
            return ("The google-genai package is not installed. "
                    "Run: pip install google-genai")
        if not self.api_key:
            return ("No Gemini API key. Paste one into Setup → Screen reading, "
                    "or set the GEMINI_API_KEY environment variable.")
        return ""

    def _get_client(self):
        if self._client is None or self._client_key != self.api_key:
            from google import genai  # noqa: PLC0415
            self._client = genai.Client(api_key=self.api_key)
            self._client_key = self.api_key
        return self._client

    # -- reading ---------------------------------------------------------

    def _encode(self, frame_bgr: np.ndarray) -> bytes:
        import cv2
        h, w = frame_bgr.shape[:2]
        if w > self.max_width:
            scale = self.max_width / float(w)
            frame_bgr = cv2.resize(frame_bgr, (self.max_width, int(h * scale)),
                                   interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", frame_bgr)
        if not ok:
            raise RuntimeError("could not encode the frame")
        return buf.tobytes()

    def read(self, frame_bgr: np.ndarray) -> ReadResult:
        """Ask the model what is on the table. Never raises."""
        if self.cooling_down:
            wait = self.cooldown_remaining()
            return ReadResult(state=TableState(
                ok=False, note=f"rate limited, retrying in {wait:.0f}s"))
        if not self.ready:
            return ReadResult(state=TableState(ok=False,
                                               note=self.unavailable_reason()),
                              error=self.unavailable_reason())

        started = time.time()
        try:
            from google.genai import types

            client = self._get_client()
            payload = self._encode(frame_bgr)
            response = client.models.generate_content(
                model=self.model,
                contents=[
                    types.Part.from_bytes(data=payload, mime_type="image/png"),
                    PROMPT,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=RESPONSE_SCHEMA,
                    temperature=0.0,
                    # Reading a table is perception, not reasoning; thinking
                    # would add latency and cost for nothing.
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
        except Exception as exc:                     # network, auth, quota, SDK
            self.stats.calls += 1
            self.stats.failures += 1
            message = f"{type(exc).__name__}: {exc}"
            if looks_rate_limited(message):
                self._note_rate_limit()
                message = (f"rate limited by the API — backing off for "
                           f"{self.cooldown_remaining():.0f}s. "
                           f"A paid tier raises this limit sharply.")
            self.stats.last_error = message
            return ReadResult(
                state=TableState(ok=False, note=message),
                latency_ms=(time.time() - started) * 1000.0,
                error=message,
            )

        latency = (time.time() - started) * 1000.0
        text = (getattr(response, "text", "") or "").strip()

        usage = getattr(response, "usage_metadata", None)
        tin = int(getattr(usage, "prompt_token_count", 0) or 0)
        tout = int(getattr(usage, "candidates_token_count", 0) or 0)

        self.stats.calls += 1
        self.stats.total_ms += latency
        self.stats.input_tokens += tin
        self.stats.output_tokens += tout
        self._note_success()

        try:
            payload_obj = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            self.stats.failures += 1
            self.stats.last_error = "model returned text that was not JSON"
            return ReadResult(
                state=TableState(ok=False, note=self.stats.last_error),
                latency_ms=latency, input_tokens=tin, output_tokens=tout,
                error=self.stats.last_error, raw=text[:400],
            )

        state = state_from_payload(payload_obj)
        if not state.ok:
            self.stats.failures += 1
            self.stats.last_error = state.note
        return ReadResult(state=state, latency_ms=latency,
                          input_tokens=tin, output_tokens=tout, raw=text[:400])


class ChangeGate:
    """Decides when the picture is worth another look.

    A blackjack table is still between deals, so re-reading an unchanged frame
    is pure spend. This waits for the picture to change and then settle, which
    also avoids catching a card mid-animation.
    """

    def __init__(self, sensitivity: float = 0.004, settle_frames: int = 1,
                 min_interval: float = 0.6, max_interval: float = 12.0) -> None:
        self.sensitivity = sensitivity
        self.settle_frames = settle_frames
        self.min_interval = min_interval
        # Look occasionally even when nothing seems to change, so a missed
        # transition cannot strand the count.
        self.max_interval = max_interval
        self._signature: Optional[np.ndarray] = None
        self._last_read_signature: Optional[np.ndarray] = None
        self._stable = 0
        self._last_read = 0.0

    @staticmethod
    def _signature_of(frame_bgr: np.ndarray) -> np.ndarray:
        import cv2
        small = cv2.resize(frame_bgr, (32, 24), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    def _difference(self, a: Optional[np.ndarray], b: np.ndarray) -> float:
        if a is None:
            return 1.0
        return float(np.mean(np.abs(a - b)))

    def should_read(self, frame_bgr: np.ndarray) -> Tuple[bool, str]:
        now = time.time()
        signature = self._signature_of(frame_bgr)
        moved = self._difference(self._signature, signature)
        self._signature = signature

        if moved > self.sensitivity:
            self._stable = 0
            return False, "moving"

        self._stable += 1
        since = now - self._last_read
        changed_since_read = self._difference(self._last_read_signature, signature)

        if self._stable >= self.settle_frames and changed_since_read > self.sensitivity:
            if since < self.min_interval:
                return False, "throttled"
            self._commit(signature, now)
            return True, "changed"

        if since >= self.max_interval:
            self._commit(signature, now)
            return True, "heartbeat"

        return False, "unchanged"

    def _commit(self, signature: np.ndarray, now: float) -> None:
        self._last_read_signature = signature
        self._last_read = now

    def force(self) -> None:
        """Make the next stable frame trigger a read."""
        self._last_read_signature = None
        self._last_read = 0.0
        self._stable = self.settle_frames
