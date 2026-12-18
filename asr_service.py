"""Speech-to-text routing and background transcription jobs.

Routing (`model="auto"`):
  language hint "en"            -> the English model (Whisper), if one is downloaded
  any other language hint       -> the Indic model
  no hint                       -> the Indic model scores the languages; audio that is
                                   confidently English throughout goes to Whisper. Anything
                                   else, code-mixed Telugu/English included, stays on the
                                   Indic model, decoded as its main Indic language

The English model is ASR_ENGLISH_MODEL when set, otherwise the first Whisper in
WHISPER_PREFERENCE that is already loaded or downloaded, so routing never starts a
multi-GB download on its own. With no Whisper available, English stays on the Indic
model (it covers English too).

Jobs run one at a time in the server process and are kept in memory for JOB_TTL_HOURS.
They do not survive a restart: a client that gets 404 for a job it submitted should
submit the audio again.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from typing import Awaitable, Callable, Dict, List, Optional, Tuple

from asr_engine import normalize_language
from model_manager import PRIORITY_NORMAL, ModelError, ModelManager

logger = logging.getLogger("asr_service")

AUTO_MODELS = {"auto", "@auto"}
WHISPER_PREFERENCE = ("whisper-large-v3", "whisper-large-v3-turbo")
ENGLISH = "en"


def is_auto(model: Optional[str]) -> bool:
    return (model or "").strip().lower() in AUTO_MODELS


class AsrRouter:
    def __init__(self, manager: ModelManager):
        self.manager = manager

    def _available(self, model_id: str) -> bool:
        spec = self.manager.models.get(model_id)
        return spec is not None and self.manager.status_of(spec) in ("loaded", "cached")

    def indic_model(self) -> str:
        return os.getenv("ASR_INDIC_MODEL") or "indic-transcribe"

    def english_model(self) -> Optional[str]:
        explicit = os.getenv("ASR_ENGLISH_MODEL")
        if explicit:
            return explicit
        return next((m for m in WHISPER_PREFERENCE if self._available(m)), None)

    def describe(self) -> dict:
        """What `model=auto` resolves to right now."""
        english = self.english_model()
        return {"indic": self.indic_model(), "english": english or self.indic_model(),
                "english_fallback_to_indic": english is None}

    async def route(self, wav, language: Optional[str],
                    priority: int = PRIORITY_NORMAL) -> Tuple[dict, Optional[str], str, Optional[dict]]:
        """Pick the model for this audio.

        Returns (spec, language to decode with, reason, language scores or None)."""
        hint = normalize_language(language)
        english = self.english_model()
        if hint == ENGLISH and english:
            return await self.manager.ensure_loaded(english, "asr"), ENGLISH, "hint:en", None
        indic = await self.manager.ensure_loaded(self.indic_model(), "asr")
        if hint:
            return indic, hint, f"hint:{hint}", None

        def score():
            scorer = getattr(self.manager.adapter(indic["id"]), "language_scores", None)
            return scorer(wav) if scorer else None

        windows = await self.manager.run(score, priority=priority)
        if not windows:             # an Indic model without language ID: let it decide
            return indic, None, "default", None
        decision = decide_language(windows, ENGLISH_MIN_PROB)
        if decision["english_only"] and english:
            return await self.manager.ensure_loaded(english, "asr"), ENGLISH, "detected:en", decision
        lang = decision["language"]
        return indic, lang, f"detected:{lang}", decision


# Whisper gets the audio only when every window is English with at least this probability.
# Anything less confident is treated as possibly code-mixed and stays on the Indic model,
# which transcribes English too; Whisper on Indic speech garbles it.
ENGLISH_MIN_PROB = float(os.getenv("ASR_ENGLISH_MIN_PROB", "0.85"))
MIXED_MIN_SHARE = 0.10      # English with at least this share marks a clip as code-mixed
INDIC_MIN_SHARE = 0.02      # below this, no Indic language is really present


def decide_language(windows: List[List[Tuple[str, float]]], english_min_prob: float = ENGLISH_MIN_PROB) -> dict:
    """Turn per-window language-ID distributions into a routing decision.

    english_only: every window's top language is English with prob >= english_min_prob.
    language: the language to decode with on the Indic model. For code-mixed audio this is
    the main Indic language (so Indic words keep their script), even when English scores higher.
    """
    totals: Dict[str, float] = {}
    for dist in windows:
        for lang, prob in dist:
            totals[lang] = totals.get(lang, 0.0) + float(prob) / len(windows)
    ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
    english_only = all(dist and dist[0][0] == ENGLISH and dist[0][1] >= english_min_prob for dist in windows)
    indic = [(lang, p) for lang, p in ranked if lang != ENGLISH]
    english_share = totals.get(ENGLISH, 0.0)
    # Not confidently English: decode as the main Indic language unless there is barely any
    # trace of one (then it is accented / noisy English, which the Indic model also handles).
    language = indic[0][0] if not english_only and indic and indic[0][1] >= INDIC_MIN_SHARE else ENGLISH
    return {
        "language": language,
        "english_only": english_only,
        "mixed_with_english": not english_only and language != ENGLISH and english_share >= MIXED_MIN_SHARE,
        "scores": [{"lang": lang, "prob": round(p, 3)} for lang, p in ranked[:5]],
        "windows": len(windows),
    }


# A runner takes (content, filename, params) and returns the result dict.
Runner = Callable[[bytes, Optional[str], dict], Awaitable[dict]]


class TranscriptionJobs:
    def __init__(self, runner: Runner, ttl_hours: float = 24.0, max_jobs: int = 1000,
                 live=None, live_hold_s: float = 0.0):
        """`live` (a live_asr.LiveSessions): while a live session is open, a job waits up to
        `live_hold_s` before it starts, so dictation is not slowed by a long backlog. The
        hold is per job and bounded, so jobs are never starved by a long live session."""
        self.runner = runner
        self.live = live
        self.live_hold_s = live_hold_s
        self.ttl = ttl_hours * 3600
        self.max_jobs = max_jobs
        self.jobs: Dict[str, dict] = {}
        self._payloads: Dict[str, Tuple[bytes, Optional[str], dict]] = {}
        self._tasks: Dict[str, asyncio.Task] = {}
        self._gate: Optional[asyncio.Semaphore] = None

    def _prune(self) -> None:
        cutoff = time.time() - self.ttl
        for jid, job in list(self.jobs.items()):
            if job["finished_at"] and job["finished_at"] < cutoff:
                self.jobs.pop(jid, None)

    def counts(self) -> dict:
        out = {"queued": 0, "running": 0, "completed": 0, "failed": 0}
        for job in self.jobs.values():
            out[job["status"]] = out.get(job["status"], 0) + 1
        return out

    def submit(self, content: bytes, filename: Optional[str], params: dict) -> dict:
        self._prune()
        active = sum(1 for j in self.jobs.values() if j["status"] in ("queued", "running"))
        if active >= self.max_jobs:
            raise ModelError("Too many transcription jobs waiting; try again later.", status=429, code="queue_full")
        jid = "asrjob_" + uuid.uuid4().hex[:16]
        self.jobs[jid] = {
            "id": jid, "object": "transcription.job", "status": "queued",
            "created_at": time.time(), "started_at": None, "finished_at": None,
            "filename": filename, "bytes": len(content),
            "params": {k: v for k, v in params.items() if k != "prompt"},
            "result": None, "error": None,
        }
        self._payloads[jid] = (content, filename, params)
        if self._gate is None:
            self._gate = asyncio.Semaphore(1)
        self._tasks[jid] = asyncio.create_task(self._run(jid))
        return self.public(jid)

    async def _run(self, jid: str) -> None:
        try:
            async with self._gate:
                job = self.jobs.get(jid)
                payload = self._payloads.pop(jid, None)
                if job is None or payload is None:      # deleted while queued
                    return
                if self.live is not None and self.live_hold_s > 0:
                    await self.live.wait_idle(self.live_hold_s)
                    if jid not in self.jobs:            # deleted while held
                        return
                job.update(status="running", started_at=time.time())
                try:
                    job["result"] = await self.runner(*payload)
                    job["status"] = "completed"
                except ModelError as e:
                    job.update(status="failed", error=_error(e.message, e.code, e.status))
                except Exception as e:
                    logger.exception("Transcription job %s failed", jid)
                    job.update(status="failed", error=_error(str(e) or type(e).__name__, "server_error", 500))
                finally:
                    job["finished_at"] = time.time()
        finally:
            self._tasks.pop(jid, None)

    def _get(self, jid: str) -> dict:
        job = self.jobs.get(jid)
        if job is None:
            raise ModelError(f"Transcription job '{jid}' was not found (finished jobs are kept "
                             f"{self.ttl / 3600:g} h and lost on restart).", status=404, code="job_not_found")
        return job

    def public(self, jid: str, include_result: bool = True) -> dict:
        job = dict(self._get(jid))
        if job["status"] == "queued":
            queued = sorted((j for j in self.jobs.values() if j["status"] == "queued"), key=lambda j: j["created_at"])
            job["queue_position"] = next(i for i, j in enumerate(queued) if j["id"] == jid) + 1
        if not include_result:
            job.pop("result", None)
        return job

    def list(self) -> List[dict]:
        self._prune()
        return [self.public(j, include_result=False)
                for j in sorted(self.jobs, key=lambda j: self.jobs[j]["created_at"], reverse=True)]

    def delete(self, jid: str) -> dict:
        """Forget a job. A queued job is cancelled; a running one finishes but its result is dropped."""
        job = self._get(jid)
        self._payloads.pop(jid, None)
        self.jobs.pop(jid, None)
        return {"id": jid, "object": "transcription.job", "deleted": True, "status_was": job["status"]}


def _error(message: str, code: str, status: int) -> dict:
    # 5xx, 409 (busy / not downloaded yet) and 429 may succeed later; other 4xx will not.
    return {"message": message, "code": code, "status": status,
            "retryable": status >= 500 or status in (409, 429)}
