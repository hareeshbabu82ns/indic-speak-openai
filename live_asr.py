"""Live (pseudo-streaming) speech to text on top of batch ASR models.

The models here (Whisper, the Indic model) decode whole clips, so live text comes from
re-transcribing a rolling window of the not-yet-committed audio:

  * Every `tick_s` of new audio the whole uncommitted window is decoded again and sent as a
    `partial` (it may change on the next pass).
  * When the speaker pauses (`silence_s` of quiet after some speech), the audio up to the pause
    is decoded once more as a `final`, and dropped from the window. A final never changes.
  * A window that reaches `max_window_s` without a pause is cut at its quietest point near the
    end, so a decode never gets longer than the models handle well (~20 s).
  * `finish()` commits whatever is left.

Silence is never decoded (Whisper invents "Thank you." on silence). Speech is found with a
simple energy detector whose threshold follows the noise floor of the session.

The decoder is injected: `decode(wav, final) -> dict` with at least "text". The server
supplies one that routes like `model=auto` and runs on the GPU thread at live priority.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, List, Optional

import numpy as np

SR = 16_000
FRAME_S = 0.02                      # energy frames of 20 ms
FRAME = int(SR * FRAME_S)

Decoder = Callable[[np.ndarray, bool], Awaitable[dict]]


def pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def frame_rms(wav: np.ndarray) -> np.ndarray:
    n = len(wav) // FRAME
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    frames = wav[: n * FRAME].reshape(n, FRAME)
    return np.sqrt(np.mean(frames * frames, axis=1))


@dataclass
class LiveConfig:
    tick_s: float = 1.0             # decode a partial after this much new audio
    silence_s: float = 0.7          # a pause this long after speech commits a final
    min_speech_s: float = 0.25      # speech needed before a pause counts
    max_window_s: float = 20.0      # never decode more than this at once
    min_rms: float = 0.008          # absolute floor for "speech" (~ -42 dBFS)
    noise_factor: float = 3.0       # speech is this many times above the noise floor
    max_noise_floor: float = 0.012  # cap, so audio that starts mid-speech is not taken as noise
    keep_silence_s: float = 0.3     # leading silence kept when trimming an all-quiet window


@dataclass
class LiveTranscriber:
    decode: Decoder
    config: LiveConfig = field(default_factory=LiveConfig)

    def __post_init__(self):
        self.buf = np.zeros(0, dtype=np.float32)   # uncommitted audio
        self.offset = 0                            # samples committed or dropped so far
        self.since_partial = 0                     # samples fed since the last partial decode
        self.noise_floor: Optional[float] = None
        self._fed_since_floor = 0
        self._carry = b""
        self.last_partial = ""
        self.finals: List[str] = []

    # -- audio in --------------------------------------------------------------
    def feed(self, wav: np.ndarray) -> None:
        if len(wav):
            self.buf = np.concatenate([self.buf, wav.astype(np.float32, copy=False)])
            self.since_partial += len(wav)
            self._fed_since_floor += len(wav)

    def feed_pcm16(self, data: bytes) -> None:
        data = self._carry + data                   # a chunk may end mid-sample
        cut = len(data) - len(data) % 2
        self._carry = data[cut:]
        self.feed(pcm16_to_float(data[:cut]))

    # -- speech detection ------------------------------------------------------
    def _speech_mask(self, rms: np.ndarray, update: bool = True) -> np.ndarray:
        if update and len(rms):
            quiet = max(float(np.percentile(rms, 10)), 1e-6)
            # The floor drops at once and rises slowly (5 % per second of audio), so a
            # long stretch of continuous speech does not raise it to speech level.
            grown = (self.noise_floor or quiet) * (1.0 + 0.05 * self._fed_since_floor / SR)
            self.noise_floor = min(grown, quiet, self.config.max_noise_floor)
            self._fed_since_floor = 0
        threshold = max(self.config.min_rms, (self.noise_floor or 0.0) * self.config.noise_factor)
        return rms > threshold

    def _find_cut(self, speech: np.ndarray) -> Optional[int]:
        """Frame to cut at: the middle of the first pause of `silence_s` that follows
        `min_speech_s` of speech. None if there is no such pause yet."""
        need_sil = max(1, int(self.config.silence_s / FRAME_S))
        need_speech = max(1, int(self.config.min_speech_s / FRAME_S))
        speech_frames, run_start, n = 0, None, len(speech)
        for i in range(n):
            if speech[i]:
                speech_frames += 1
                run_start = None
                continue
            if run_start is None:
                run_start = i
            if speech_frames >= need_speech and i - run_start + 1 >= need_sil:
                j = i
                while j + 1 < n and not speech[j + 1]:
                    j += 1
                if j + 1 < n:                       # speech resumes: cut mid-pause
                    return (run_start + j + 1) // 2
                return run_start + need_sil // 2   # quiet to the end: keep a little of it
        return None

    @staticmethod
    def _force_cut(rms: np.ndarray) -> int:
        """Window is full with no clean pause: cut at the quietest point of its last 40 %
        (smoothed over 100 ms, so a dip inside a word is not chosen)."""
        lo = int(len(rms) * 0.6)
        smooth = np.convolve(rms, np.ones(5) / 5, mode="same")
        return lo + int(np.argmin(smooth[lo:]))

    # -- one step --------------------------------------------------------------
    async def poll(self, partials: bool = True) -> List[dict]:
        """Commit or re-decode as the audio fed so far allows. Returns events to send."""
        events: List[dict] = []
        cfg = self.config
        while True:
            rms = frame_rms(self.buf)
            speech = self._speech_mask(rms)
            if not speech.any():
                # Nothing said yet: keep only a little trailing audio, decode nothing.
                keep = int(cfg.keep_silence_s * SR)
                if len(self.buf) > keep + FRAME:
                    drop = len(self.buf) - keep
                    self.buf = self.buf[drop:]
                    self.offset += drop
                self.since_partial = 0
                return events
            cut = self._find_cut(speech)
            if cut is None and len(self.buf) >= int(cfg.max_window_s * SR):
                cut = self._force_cut(rms)
            if cut is None:
                break
            ev = await self._commit(cut * FRAME)
            if ev:
                events.append(ev)
        if partials and self.since_partial >= int(cfg.tick_s * SR):
            self.since_partial = 0
            t0 = time.monotonic()
            out = await self.decode(self.buf, False)
            text = (out.get("text") or "").strip()
            if text != self.last_partial:
                self.last_partial = text
                events.append({"type": "partial", "text": text,
                               "decode_s": round(time.monotonic() - t0, 3),
                               "window_s": round(len(self.buf) / SR, 2)})
        return events

    async def _commit(self, cut: int) -> Optional[dict]:
        cut = max(FRAME, min(cut, len(self.buf)))
        piece, self.buf = self.buf[:cut], self.buf[cut:]
        start = self.offset / SR
        self.offset += cut
        self.since_partial = len(self.buf)
        self.last_partial = ""
        if not self._speech_mask(frame_rms(piece), update=False).any():
            return None
        out = await self.decode(piece, True)
        text = (out.get("text") or "").strip()
        if not text:
            return {"type": "partial", "text": ""}
        self.finals.append(text)
        ev = {k: v for k, v in out.items() if k != "text"}
        ev.update(type="final", text=text, start=round(start, 2), end=round(self.offset / SR, 2))
        return ev

    async def finish(self) -> List[dict]:
        """End of stream: commit everything left."""
        events = await self.poll(partials=False)
        if len(self.buf):
            ev = await self._commit(len(self.buf))
            if ev:
                events.append(ev)
        return events

    def text(self) -> str:
        return " ".join(self.finals)


class LiveSessions:
    """Counts live sessions, so the job queue can give way while someone is dictating."""

    def __init__(self, max_sessions: int = 2):
        self.max_sessions = max_sessions
        self.active = 0
        self._idle = asyncio.Event()
        self._idle.set()

    def try_open(self) -> bool:
        if self.active >= self.max_sessions:
            return False
        self.active += 1
        self._idle.clear()
        return True

    def close(self) -> None:
        self.active = max(0, self.active - 1)
        if self.active == 0:
            self._idle.set()

    async def wait_idle(self, timeout: float) -> bool:
        """Wait until no live session is open, at most `timeout` seconds. True if idle."""
        if self.active == 0 or timeout <= 0:
            return self.active == 0
        try:
            await asyncio.wait_for(self._idle.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False
