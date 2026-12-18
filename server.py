"""Universal AI Serving Platform - Phase 1: Text-to-Speech and Speech-to-Text.

OpenAI-compatible FastAPI server with dynamic model lifecycle management
(register, download, load, unload, delete) for Hugging Face TTS and ASR models,
accelerated on Apple Silicon (MLX / PyTorch MPS) with CPU fallback.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from urllib.parse import quote

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, File, Form, Query, Request, UploadFile, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402

import asr_engine  # noqa: E402
import asr_service  # noqa: E402
import live_asr  # noqa: E402
import translation_engine  # noqa: E402
import tts_engine  # noqa: E402
from audio_utils import (ASR_SR, AUDIO_FORMATS, STREAMABLE_FORMATS, TTS_SR, Mp3StreamEncoder, decode_audio,  # noqa: E402
                         encode_audio, float_to_pcm16, format_srt, format_vtt, has_ffmpeg, resample,
                         streaming_wav_header)
from model_manager import MODALITIES, PRIORITY_LIVE, SUPPORTED_MODALITIES, ModelError, ModelManager  # noqa: E402

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("server")
for _noisy in ("httpx", "httpx2", "httpcore"):      # one line per Hub request otherwise
    logging.getLogger(_noisy).setLevel(logging.WARNING)

VERSION = "2.0.0"
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
GENERATED_DIR = DATA_DIR / "generated"
TRANSCRIPTS_DIR = DATA_DIR / "transcriptions"
UPLOADS_DIR = DATA_DIR / "uploads"
STATIC_DIR = BASE_DIR / "static"
for _d in (GENERATED_DIR, GENERATED_DIR / "images", TRANSCRIPTS_DIR, UPLOADS_DIR, DATA_DIR / "cache"):
    _d.mkdir(parents=True, exist_ok=True)

MAX_INPUT_CHARS = int(os.getenv("MAX_INPUT_CHARS", "20000"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))
FILE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")

manager = ModelManager(os.getenv("MODELS_CONFIG", str(BASE_DIR / "config" / "models.json")))
manager.register_factory("tts", tts_engine.create_adapter)
manager.register_factory("asr", asr_engine.create_adapter)
manager.register_factory("translation", translation_engine.create_adapter)
asr_router = asr_service.AsrRouter(manager)
MAX_TRANSLATION_CHARS = int(os.getenv("MAX_TRANSLATION_CHARS", "100000"))


# ----------------------------------------------------------------------------
# App + lifecycle
# ----------------------------------------------------------------------------
async def _preload(names: List[str]) -> None:
    for name in names:
        # "defaults" = default TTS + ASR; translation models are large and gated, so preload them by id.
        targets = [manager.defaults.get(m) for m in ("tts", "asr")] if name == "defaults" else [name]
        for target in filter(None, targets):
            try:
                await manager.ensure_loaded(target)
            except Exception as e:
                logger.error("Preload of '%s' failed: %s", target, getattr(e, "message", e))


async def _idle_reaper() -> None:
    while True:
        await asyncio.sleep(30)
        try:
            unloaded = await manager.unload_idle()
            if unloaded:
                logger.info("Unloaded idle models: %s", ", ".join(unloaded))
        except Exception as e:
            logger.warning("Idle unload failed: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    preload = [p.strip() for p in os.getenv("PRELOAD_MODELS", "").split(",") if p.strip()]
    background = [asyncio.create_task(_idle_reaper())]
    if preload:
        logger.info("Preloading in the background: %s", ", ".join(preload))
        background.append(asyncio.create_task(_preload(preload)))
    logger.info("Server ready. %d models registered; defaults: %s", len(manager.models), manager.defaults)
    yield
    for task in background:
        task.cancel()
    manager.shutdown()


app = FastAPI(
    title="Universal AI Serving Platform (Phase 1: TTS + ASR)",
    description="OpenAI-compatible speech synthesis and transcription with Hugging Face model lifecycle management.",
    version=VERSION,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
    expose_headers=["Content-Disposition", "X-File-Id", "X-File-Url", "X-Audio-Duration", "X-Generation-Time",
                    "X-RTF", "X-Model", "X-Voice", "X-Sample-Rate", "X-Language", "X-Script-Mode",
                    "X-Target-Language", "X-ASR-Route", "Location"],
)


def _error(status: int, message: str, code: str = "invalid_request_error", param: Optional[str] = None) -> JSONResponse:
    kind = "invalid_request_error" if status < 500 else "server_error"
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind, "param": param, "code": code}})


@app.exception_handler(ModelError)
async def _model_error(_: Request, exc: ModelError):
    return _error(exc.status, exc.message, exc.code, exc.param)


@app.exception_handler(StarletteHTTPException)
async def _http_error(_: Request, exc: StarletteHTTPException):
    return _error(exc.status_code, str(exc.detail), "not_found" if exc.status_code == 404 else "http_error")


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    loc = [str(p) for p in first.get("loc", []) if p not in ("body", "query", "path")]
    param = ".".join(loc) or None
    return _error(400, f"{param + ': ' if param else ''}{first.get('msg', 'Invalid request')}", "invalid_request_error", param)


@app.exception_handler(Exception)
async def _unhandled(_: Request, exc: Exception):
    logger.exception("Unhandled error")
    return _error(500, f"{type(exc).__name__}: {exc}", "internal_error")


# ----------------------------------------------------------------------------
# Saved files (TTS audio, ASR transcripts + their uploads)
# ----------------------------------------------------------------------------
def _new_file_id(prefix: str) -> str:
    return f"{prefix}_{int(time.time())}_{uuid.uuid4().hex[:8]}"


def _check_file_id(file_id: str) -> str:
    if not FILE_ID_RE.fullmatch(file_id):
        raise ModelError("Invalid file id.", status=400, code="invalid_file_id", param="file_id")
    return file_id


def _save_tts(file_id: str, audio: bytes, fmt: str, duration: float, meta: dict) -> dict:
    ext = AUDIO_FORMATS[fmt][1]
    path = GENERATED_DIR / f"{file_id}.{ext}"
    path.write_bytes(audio)
    record = {
        "id": file_id, "type": "tts", "filename": path.name, "format": fmt,
        "duration": round(duration, 3), "size_bytes": len(audio),
        "created": int(time.time()), "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), **meta,
    }
    (GENERATED_DIR / f"{file_id}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return record


def _save_transcript(file_id: str, record: dict, model_id: str, filename: Optional[str],
                     upload: Optional[bytes], stats: dict) -> None:
    saved = {
        "id": file_id, "type": "asr", "filename": filename or f"{file_id}.wav", "model": model_id,
        "created": int(time.time()), "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "stats": stats, **record,
    }
    if upload is not None:
        ext = Path(filename or "").suffix.lower()
        ext = ext if re.fullmatch(r"\.[a-z0-9]{1,5}", ext or "") else ".wav"
        (UPLOADS_DIR / f"{file_id}{ext}").write_bytes(upload)
        saved["audio_file"] = f"{file_id}{ext}"
        saved["size_bytes"] = len(upload)
    (TRANSCRIPTS_DIR / f"{file_id}.json").write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _tts_audio_path(file_id: str) -> Optional[Path]:
    for p in GENERATED_DIR.glob(f"{file_id}.*"):
        if p.suffix != ".json" and p.stem == file_id:
            return p
    return None


def _upload_path(file_id: str) -> Optional[Path]:
    for p in UPLOADS_DIR.glob(f"{file_id}.*"):
        if p.stem == file_id:
            return p
    return None


_MEDIA_BY_EXT = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".flac": "audio/flac", ".ogg": "audio/ogg",
                 ".raw": "audio/pcm", ".m4a": "audio/mp4", ".webm": "audio/webm", ".mp4": "audio/mp4"}


def _list_files() -> List[dict]:
    items: List[dict] = []
    for meta_path in GENERATED_DIR.glob("*.json"):
        rec = _read_json(meta_path)
        if not rec or not _tts_audio_path(meta_path.stem):
            continue
        rec.setdefault("id", meta_path.stem)
        rec["type"] = "tts"
        rec.pop("path", None)
        rec["audio_url"] = f"/v1/audio/files/{rec['id']}"
        items.append(rec)
    for meta_path in TRANSCRIPTS_DIR.glob("*.json"):
        rec = _read_json(meta_path)
        if not rec:
            continue
        rec.setdefault("id", meta_path.stem)
        rec["type"] = "asr"
        rec["audio_url"] = f"/v1/audio/files/{rec['id']}?audio=true" if _upload_path(rec["id"]) else None
        items.append(rec)
    for rec in items:
        rec["url"] = f"/v1/audio/files/{rec['id']}"
        rec["download_url"] = f"/v1/audio/files/{rec['id']}/download"
    items.sort(key=lambda r: (r.get("created") or 0, r.get("created_at", "")), reverse=True)
    return items


# ----------------------------------------------------------------------------
# Text-to-Speech
# ----------------------------------------------------------------------------
class SpeechRequest(BaseModel):
    model: Optional[str] = Field(default=None, description="TTS model id or alias (indic-speak-mlx, indic-speak-torch, kokoro-82m, tts-1, ...). Defaults to the default TTS model.")
    input: str = Field(..., description="Text to synthesise")
    voice: Optional[str] = Field(default=None, description="Voice name (e.g. Sravani, Amit) or OpenAI alias (alloy, echo, fable, onyx, nova, shimmer)")
    response_format: Optional[str] = Field(default="mp3", description="mp3, wav, flac, pcm (16-bit LE) or opus")
    speed: Optional[float] = Field(default=1.0, ge=0.25, le=4.0, description="Playback speed, 0.25-4.0")
    style: Optional[str] = Field(default="NEUTRAL", description="Delivery style / emotion tag")
    stream: Optional[bool] = Field(default=False, description="Stream audio chunks as they are generated")
    save: Optional[bool] = Field(default=True, description="Keep the audio on the server for later download")
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0, description="Sampling temperature (model default 0.6)")
    seed: Optional[int] = Field(default=None, description="Seed for reproducible sampling")
    instructions: Optional[str] = Field(default=None, description="Accepted for OpenAI compatibility; used as style when `style` is unset")


def _header_value(value: str) -> str:
    """HTTP headers are latin-1; percent-encode names like 'anuṣṭubh'."""
    try:
        value.encode("latin-1")
        return value
    except UnicodeEncodeError:
        return quote(value)


@app.post("/v1/audio/speech", tags=["Audio"])
async def audio_speech(req: SpeechRequest):
    """OpenAI-compatible speech synthesis."""
    fmt = (req.response_format or "mp3").lower()
    if fmt not in AUDIO_FORMATS:
        raise ModelError(f"response_format must be one of {', '.join(AUDIO_FORMATS)}.", param="response_format")
    text = (req.input or "").strip()
    if not text:
        raise ModelError("input must not be empty.", param="input")
    if len(text) > MAX_INPUT_CHARS:
        raise ModelError(f"input is {len(text)} characters; the limit is {MAX_INPUT_CHARS}.", param="input")
    if req.stream and fmt not in STREAMABLE_FORMATS:
        raise ModelError(f"Streaming supports {', '.join(STREAMABLE_FORMATS)}; got '{fmt}'.", param="response_format")

    spec = await manager.ensure_loaded(req.model, "tts")
    defaults = spec.get("default_params", {})
    voice = req.voice or defaults.get("voice")
    style = req.style
    if style in (None, "", "NEUTRAL") and req.instructions in tts_engine.AVAILABLE_STYLES:
        style = req.instructions
    speed = float(req.speed or defaults.get("speed") or 1.0)
    params: Dict[str, Any] = {"temperature": req.temperature if req.temperature is not None else defaults.get("temperature", 0.6)}
    if req.seed is not None:
        params["seed"] = req.seed
    if req.instructions:
        params["instructions"] = req.instructions
    save = req.save is not False
    file_id = _new_file_id("tts")
    media_type, ext, _ = AUDIO_FORMATS[fmt]
    base_meta = {"text": text, "model": spec["id"], "speed": speed}
    headers = {"X-Model": spec["id"], "X-Sample-Rate": str(TTS_SR)}
    if save:
        headers.update({"X-File-Id": file_id, "X-File-Url": f"/v1/audio/files/{file_id}"})

    if req.stream:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        cancel = threading.Event()

        def emit(data: Optional[bytes]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, data)

        def job() -> None:
            import numpy as np
            chunks, t0, ttfa = [], time.time(), None
            encoder = Mp3StreamEncoder(emit) if fmt == "mp3" else None
            adapter = None
            try:
                adapter = manager.adapter(spec["id"])
                for chunk in tts_engine.stream_synthesis(adapter, text, voice, style, speed, params, cancel):
                    if ttfa is None:
                        ttfa = time.time() - t0
                    chunks.append(chunk)
                    if encoder is not None:
                        encoder.write(chunk)
                    else:
                        emit(float_to_pcm16(chunk))
            except Exception:
                logger.exception("Streaming synthesis failed")
            finally:
                if encoder is not None:
                    encoder.close()
                if save and chunks and adapter is not None:
                    try:
                        wav = np.concatenate(chunks)
                        total, audio_s = time.time() - t0, len(wav) / TTS_SR
                        _save_tts(file_id, encode_audio(wav, fmt), fmt, audio_s, {
                            **base_meta, "voice": adapter.resolve_voice(voice),
                            "style": tts_engine.normalize_style(style) or "NEUTRAL", "streamed": True,
                            "stats": {"engine": adapter.engine, "total_s": round(total, 3), "audio_s": round(audio_s, 3),
                                      "rtf": round(total / max(audio_s, 1e-4), 3), "ttfa_s": round(ttfa or total, 3)},
                        })
                    except Exception:
                        logger.exception("Could not save streamed audio")
                emit(None)

        manager.submit(job)

        async def body():
            try:
                if fmt == "wav":
                    yield streaming_wav_header(TTS_SR)
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    yield item
            finally:
                cancel.set()        # client went away: stop generating

        headers["Content-Disposition"] = f'inline; filename="{file_id}.{ext}"'
        return StreamingResponse(body(), media_type=media_type, headers=headers)

    def job():
        adapter = manager.adapter(spec["id"])
        wav, stats = tts_engine.synthesize(adapter, text, voice, style, speed, params)
        audio = encode_audio(wav, fmt)
        if save:
            _save_tts(file_id, audio, fmt, stats["audio_s"],
                      {**base_meta, "voice": stats["voice"], "style": stats["style"], "streamed": False, "stats": stats})
        return audio, stats

    audio, stats = await manager.run(job)
    headers.update({
        "Content-Disposition": f'attachment; filename="{file_id}.{ext}"',
        "X-Audio-Duration": str(stats["audio_s"]), "X-Generation-Time": str(stats["total_s"]),
        "X-RTF": str(stats["rtf"]), "X-Voice": _header_value(stats["voice"]),
    })
    return Response(content=audio, media_type=media_type, headers=headers)


@app.get("/v1/audio/voices", tags=["Audio"])
async def list_voices(model: Optional[str] = Query(None, description="TTS model id; defaults to the default TTS model")):
    """Voice catalog. Top-level fields describe `model`; `models` holds every registered TTS model."""
    per_model = {}
    for spec in list(manager.models.values()):
        if spec["modality"] == "tts":
            cat = tts_engine.catalog_for(spec)
            per_model[spec["id"]] = {"voices": cat["voices"], "openai_aliases": cat["openai_aliases"],
                                     "styles": cat["styles"], "default_voice": cat["default_voice"]}
    if not per_model:
        return {"model": None, "voices": {}, "openai_aliases": {}, "styles": [], "by_language": {}, "models": {}}
    spec = manager.resolve(model, "tts")
    current = per_model[spec["id"]]
    by_language: Dict[str, Dict[str, List[str]]] = {}
    for name, v in current["voices"].items():
        by_language.setdefault(v.get("lang_name") or "Default", {}).setdefault(v.get("gender") or "Voice", []).append(name)
    return {"model": spec["id"], **current, "count": len(current["voices"]), "by_language": by_language, "models": per_model}


# ----------------------------------------------------------------------------
# Speech-to-Text
# ----------------------------------------------------------------------------
async def _read_upload(file: UploadFile) -> bytes:
    content = await file.read()
    if not content:
        raise ModelError("Uploaded file is empty.", param="file")
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ModelError(f"Upload exceeds {MAX_UPLOAD_MB} MB.", status=413, code="file_too_large", param="file")
    return content


async def _run_asr(content: bytes, model: Optional[str], language: Optional[str], prompt: Optional[str],
                   temperature: float, mode: str, task: str, chunk_seconds: float):
    """Decode, pick and load the model, transcribe. Returns (record, spec, stats).

    `model="auto"` routes between the Indic model and Whisper (see asr_service)."""
    try:
        wav = await asyncio.get_running_loop().run_in_executor(None, decode_audio, content, ASR_SR)
    except ValueError as e:
        raise ModelError(str(e), param="file", code="invalid_audio")
    route, lid = None, None
    if asr_service.is_auto(model):
        spec, language, route, lid = await asr_router.route(wav, language)
    else:
        spec = await manager.ensure_loaded(model, "asr")
    defaults = spec.get("default_params", {})
    language = language if language is not None else defaults.get("language")
    mode = asr_engine.normalize_mode(mode or defaults.get("mode"))

    def job():
        t0 = time.time()
        adapter = manager.adapter(spec["id"])
        record = asr_engine.transcribe(adapter, wav, language, mode, task, temperature, prompt, chunk_seconds)
        elapsed = time.time() - t0
        return record, {"engine": adapter.engine, "total_s": round(elapsed, 3),
                        "rtf": round(elapsed / max(record["duration"], 1e-4), 3)}

    record, stats = await manager.run(job)
    if route:
        stats["route"] = route
    if lid:
        stats["language_id"] = lid
    return record, spec, stats


async def _transcribe(file: UploadFile, model: Optional[str], language: Optional[str], prompt: Optional[str],
                      response_format: str, temperature: float, mode: str, save: bool, task: str, chunk_seconds: float):
    fmt = (response_format or "json").lower()
    if fmt not in asr_engine.RESPONSE_FORMATS:
        raise ModelError(f"response_format must be one of {', '.join(asr_engine.RESPONSE_FORMATS)}.", param="response_format")
    content = await _read_upload(file)
    record, spec, stats = await _run_asr(content, model, language, prompt, temperature, mode, task, chunk_seconds)
    headers = {"X-Model": spec["id"], "X-Language": str(record["language"]), "X-Generation-Time": str(stats["total_s"]),
               "X-Script-Mode": record["mode"]}
    if stats.get("route"):
        headers["X-ASR-Route"] = stats["route"]
    if save:
        file_id = _new_file_id("asr")
        _save_transcript(file_id, record, spec["id"], file.filename, content, stats)
        headers.update({"X-File-Id": file_id, "X-File-Url": f"/v1/audio/files/{file_id}"})
    body, media_type = asr_engine.format_transcript(record, fmt)
    if isinstance(body, str):
        return PlainTextResponse(body, media_type=media_type, headers=headers)
    return JSONResponse(body, headers=headers)


@app.post("/v1/audio/transcriptions", tags=["Audio"])
async def audio_transcriptions(
    file: UploadFile = File(..., description="Audio file (wav, mp3, m4a, ogg, webm, flac)"),
    model: Optional[str] = Form(None, description="ASR model id or alias (indic-transcribe, whisper-large-v3, whisper-1, ...), "
                                                  "or 'auto' to route English to Whisper and Indic languages to the Indic model"),
    language: Optional[str] = Form(None, description="ISO-639 language code, or 'auto' / omitted for detection"),
    prompt: Optional[str] = Form(None, description="Optional context prompt (Whisper models)"),
    response_format: str = Form("json", description="json, text, verbose_json, srt or vtt"),
    temperature: float = Form(0.0, ge=0.0, le=1.0),
    mode: str = Form("native", description="Indic script mode: native, mixed (itn) or romanised"),
    save: bool = Form(True, description="Keep the upload and transcript on the server"),
    chunk_seconds: float = Form(30.0, ge=5.0, le=30.0, description="Max segment length; lower gives finer subtitle timestamps at a small accuracy cost"),
):
    """OpenAI-compatible transcription."""
    return await _transcribe(file, model, language, prompt, response_format, temperature, mode, save, "transcribe", chunk_seconds)


async def _job_runner(content: bytes, filename: Optional[str], params: dict) -> dict:
    record, spec, stats = await _run_asr(content, params["model"], params["language"], params.get("prompt"),
                                         params["temperature"], params["mode"], "transcribe", params["chunk_seconds"])
    result = {k: record[k] for k in ("task", "language", "duration", "text", "segments", "mode")}
    result.update(model=spec["id"], route=stats.get("route"), stats=stats)
    lid = stats.get("language_id") or {}
    result["language_scores"] = lid.get("scores")
    if params.get("save"):
        file_id = _new_file_id("asr")
        _save_transcript(file_id, record, spec["id"], filename, content, stats)
        result["file_id"] = file_id
    return result


live_sessions = live_asr.LiveSessions(max_sessions=int(os.getenv("ASR_LIVE_MAX_SESSIONS", "2")))
asr_jobs = asr_service.TranscriptionJobs(_job_runner, ttl_hours=float(os.getenv("ASR_JOB_TTL_HOURS", "24")),
                                         live=live_sessions, live_hold_s=float(os.getenv("ASR_LIVE_JOB_HOLD_S", "20")))
LIVE_MAX_SECONDS = float(os.getenv("ASR_LIVE_MAX_SECONDS", "900"))
LIVE_REROUTE_UNDER_S = 3.0      # auto routing decided on less audio than this is re-checked


@app.post("/v1/audio/transcriptions/jobs", tags=["Audio"], status_code=202)
async def create_transcription_job(
    file: UploadFile = File(..., description="Audio file (wav, mp3, m4a, ogg, webm, flac)"),
    model: str = Form("auto", description="'auto' (default) routes English to Whisper and Indic languages to the Indic model; "
                                          "or any ASR model id"),
    language: Optional[str] = Form(None, description="Optional language hint (ISO-639); omitted = detect"),
    prompt: Optional[str] = Form(None, description="Optional context prompt (Whisper models)"),
    temperature: float = Form(0.0, ge=0.0, le=1.0),
    mode: str = Form("native", description="Indic script mode: native, mixed (itn) or romanised"),
    save: bool = Form(False, description="Also keep the upload and transcript on this server (off by default)"),
    chunk_seconds: float = Form(30.0, ge=5.0, le=30.0),
):
    """Queue a transcription and return a job id at once. Poll GET /v1/audio/transcriptions/jobs/{id}
    until status is completed (result holds text, language, segments) or failed (error.retryable says
    whether submitting again may help). Jobs run one at a time; DELETE the job once you have the result."""
    content = await _read_upload(file)
    params = {"model": model, "language": language, "prompt": prompt, "temperature": temperature,
              "mode": mode, "save": save, "chunk_seconds": chunk_seconds}
    job = asr_jobs.submit(content, file.filename, params)
    return JSONResponse(job, status_code=202, headers={"Location": f"/v1/audio/transcriptions/jobs/{job['id']}"})


@app.get("/v1/audio/transcriptions/jobs", tags=["Audio"])
async def list_transcription_jobs():
    """Jobs still held in memory, newest first (without results)."""
    return {"object": "list", "data": asr_jobs.list(), "counts": asr_jobs.counts()}


@app.get("/v1/audio/transcriptions/jobs/{job_id}", tags=["Audio"])
async def get_transcription_job(job_id: str):
    """Status: queued, running, completed or failed. 404 when unknown (expired or the server restarted)."""
    return asr_jobs.public(job_id)


@app.delete("/v1/audio/transcriptions/jobs/{job_id}", tags=["Audio"])
async def delete_transcription_job(job_id: str):
    """Forget a job and its transcript; a queued job is cancelled."""
    return asr_jobs.delete(job_id)


def _live_decoder(model: str, language: Optional[str], mode: Optional[str]):
    """decode(wav, final) for live_asr: `model=auto` routing as for uploads, run on the GPU
    thread ahead of queued requests and jobs. Auto routing is decided on the first audio and
    re-checked on each committed utterance (and while it rests on under 3 s of audio)."""
    hint = asr_engine.normalize_language(language)
    route: Dict[str, Any] = {}

    async def decode(wav, final: bool) -> dict:
        seconds = len(wav) / ASR_SR
        if asr_service.is_auto(model):
            if not route or final or (route["seconds"] < LIVE_REROUTE_UNDER_S and seconds > route["seconds"]):
                spec, lang, reason, _ = await asr_router.route(wav, hint, priority=PRIORITY_LIVE)
                route.update(spec=spec, lang=lang, reason=reason, seconds=seconds)
            spec, lang, reason = route["spec"], route["lang"], route["reason"]
        else:
            spec, lang, reason = await manager.ensure_loaded(model, "asr"), hint, None
        defaults = spec.get("default_params", {})
        lang = lang if lang is not None else defaults.get("language")
        script = asr_engine.normalize_mode(mode or defaults.get("mode"))

        def job():
            adapter = manager.adapter(spec["id"])
            return asr_engine.transcribe(adapter, wav, lang, script, "transcribe", 0.0, None, 30.0)

        record = await manager.run(job, priority=PRIORITY_LIVE)
        return {"text": record["text"], "model": spec["id"], "language": record["language"], "route": reason}

    return decode


@app.websocket("/v1/audio/transcriptions/stream")
async def transcription_stream(ws: WebSocket, model: str = "auto", language: Optional[str] = None,
                               mode: Optional[str] = None, format: str = "pcm16", sample_rate: int = ASR_SR):
    """Live speech to text over a WebSocket.

    Query: model (default auto), language (en, te, ... or auto), mode (native / mixed /
    romanised), format=pcm16 (mono signed 16-bit little-endian), sample_rate (default 16000).
    Client -> server: binary audio frames; text {"type": "stop"} to end (the rest is committed).
    Server -> client: {"type": "ready"}, {"type": "partial", "text"} (the uncommitted tail, may
    change), {"type": "final", "text", "start", "end", "model", "language", "route"} (never
    changes), {"type": "error", "message"}, and {"type": "done", "text"} before it closes."""
    await ws.accept()
    if format.lower() not in ("pcm16", "s16le", "pcm"):
        await ws.send_json({"type": "error", "message": "format must be pcm16 (mono s16le)."})
        await ws.close(code=1003)
        return
    if not 8000 <= sample_rate <= 96000:
        await ws.send_json({"type": "error", "message": "sample_rate must be 8000 to 96000."})
        await ws.close(code=1003)
        return
    if not live_sessions.try_open():
        await ws.send_json({"type": "error", "message": "Too many live sessions; try again shortly.", "code": "busy"})
        await ws.close(code=1013)
        return
    session = "live_" + uuid.uuid4().hex[:12]
    lt = live_asr.LiveTranscriber(_live_decoder(model, language, mode))
    fed = asyncio.Event()
    stopping = False
    received = 0
    carry = b""

    async def process():
        while True:
            await fed.wait()
            fed.clear()
            for ev in await lt.poll(partials=not stopping):
                await ws.send_json(ev)
            if stopping and not fed.is_set():
                for ev in await lt.finish():
                    await ws.send_json(ev)
                await ws.send_json({"type": "done", "text": lt.text(), "seconds": round(received / ASR_SR, 2)})
                return

    logger.info("Live session %s opened (model=%s, language=%s)", session, model, language or "auto")
    worker = asyncio.create_task(process())
    try:
        await ws.send_json({"type": "ready", "session": session, "model": model,
                            "language": asr_engine.normalize_language(language) or "auto", "sample_rate": ASR_SR})
        while not worker.done():
            recv = asyncio.create_task(ws.receive())
            done, _ = await asyncio.wait({recv, worker}, return_when=asyncio.FIRST_COMPLETED)
            if recv not in done:
                recv.cancel()
                break
            msg = recv.result()
            if msg["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(msg.get("code", 1000))
            if msg.get("bytes") is not None:
                if stopping:
                    continue
                data = carry + msg["bytes"]
                carry = data[len(data) - len(data) % 2:]
                wav = live_asr.pcm16_to_float(data[:len(data) - len(data) % 2])
                if sample_rate != ASR_SR:
                    wav = await asyncio.get_running_loop().run_in_executor(None, resample, wav, sample_rate, ASR_SR)
                lt.feed(wav)
                received += len(wav)
                if received >= LIVE_MAX_SECONDS * ASR_SR:
                    stopping = True
                fed.set()
            elif msg.get("text"):
                try:
                    cmd = json.loads(msg["text"])
                except ValueError:
                    cmd = {}
                if cmd.get("type") == "stop":
                    stopping = True
                    fed.set()
        await worker            # raises if processing failed
        await ws.close()
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.exception("Live session %s failed", session)
        try:
            msg = e.message if isinstance(e, ModelError) else (str(e) or type(e).__name__)
            await ws.send_json({"type": "error", "message": msg})
            await ws.close(code=1011)
        except Exception:
            pass
    finally:
        worker.cancel()
        live_sessions.close()
        logger.info("Live session %s closed after %.1f s of audio", session, received / ASR_SR)


@app.post("/v1/audio/translations", tags=["Audio"])
async def audio_translations(
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    response_format: str = Form("json"),
    temperature: float = Form(0.0, ge=0.0, le=1.0),
    save: bool = Form(True),
):
    """OpenAI-compatible translation. Whisper models translate to English; Indic-Transcribe
    returns a romanised (Latin script) transliteration."""
    return await _transcribe(file, model, None, prompt, response_format, temperature, "romanised", save, "translate", 30.0)


@app.get("/v1/audio/languages", tags=["Audio"])
async def list_languages(model: Optional[str] = Query(None, description="ASR model id; defaults to the default ASR model")):
    """Supported ASR languages and script modes."""
    per_model = {s["id"]: asr_engine.catalog_for(s) for s in list(manager.models.values()) if s["modality"] == "asr"}
    if not per_model:
        return {"model": None, "languages": {}, "modes": [], "models": {}}
    spec = manager.resolve(model, "asr")
    current = per_model[spec["id"]]
    return {"model": spec["id"], "languages": current["languages"], "modes": current["modes"],
            "count": len(current["languages"]), "models": per_model}


# ----------------------------------------------------------------------------
# Text translation (OpenAI chat completions + structured /v1/translations)
# ----------------------------------------------------------------------------
class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Optional[Union[str, List[Dict[str, Any]]]] = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")     # accept (and ignore) other OpenAI fields: stop, seed, user, ...
    model: Optional[str] = Field(default=None, description="Translation model id (indic-translate, ...). Defaults to the default translation model.")
    messages: List[ChatMessage] = Field(..., description="The last user message is translated; system messages are ignored (the model is single-turn).")
    stream: Optional[bool] = False
    stream_options: Optional[Dict[str, Any]] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    n: Optional[int] = Field(default=1, ge=1, le=1)
    # Extensions (pass with `extra_body` in the OpenAI SDK). With target_language set, the last user
    # message is treated as plain source text and wrapped in the model's prompt format.
    target_language: Optional[str] = Field(default=None, description="Target language code or name, e.g. hi, Telugu, tam_Taml")
    task: Optional[str] = Field(default=None, description="translate (default) or transliterate")
    script: Optional[str] = Field(default=None, description="native (default), roman or code-mixed")


class TranslationRequest(BaseModel):
    model: Optional[str] = Field(default=None, description="Translation model id; defaults to the default translation model")
    input: Union[str, List[str]] = Field(..., description="Text, or a list of texts translated one by one")
    target_language: str = Field(..., description="Target language code or name: hi, te, Tamil, mni_Beng, 'Hindi (Roman)', ...")
    source_language: Optional[str] = Field(default=None, description="Informational only: the model detects the source language")
    task: Optional[str] = Field(default="translate", description="translate or transliterate")
    script: Optional[str] = Field(default="native", description="Output script: native, roman or code-mixed")
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0, description="0 (greedy) is recommended")
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=None, ge=1, description="Per input; sized from the input when omitted")
    stream: Optional[bool] = Field(default=False, description="Server-sent events with text deltas")


def _sse(obj: Any) -> bytes:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")


def _message_text(msg: ChatMessage) -> str:
    if isinstance(msg.content, str):
        return msg.content
    parts = []
    for part in msg.content or []:
        if part.get("type") in ("text", "input_text"):
            parts.append(part.get("text") or "")
        else:
            raise ModelError("Translation models accept text content only.", param="messages")
    return "".join(parts)


def _resolve_translation_model(model: Optional[str]) -> dict:
    spec = manager.resolve(model, None if model else "translation")
    if spec["modality"] in ("llm", "vlm"):
        raise ModelError(f"Chat with '{spec['modality']}' models arrives in phase 2; this server currently serves "
                         "translation models on /v1/chat/completions.", status=501, code="modality_not_supported")
    if spec["modality"] != "translation":
        raise ModelError(f"Model '{spec['id']}' is a {spec['modality']} model and cannot serve translation requests.",
                         param="model", code="model_modality_mismatch")
    return spec


def _sampling(spec: dict, temperature: Optional[float], top_p: Optional[float]) -> tuple:
    d = spec.get("default_params", {})
    return (float(temperature if temperature is not None else d.get("temperature", 0.0)),
            float(top_p if top_p is not None else d.get("top_p", 1.0)))


def _run_streaming(job_items: List[dict], spec: dict, temperature: float, top_p: float, max_tokens: Optional[int]):
    """Start generation on the GPU worker; return (queue, cancel). Queue items:
    ("delta", index, text) | ("done", index, result) | ("error", message) | None (end)."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    cancel = threading.Event()

    def emit(item) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, item)

    def job() -> None:
        try:
            adapter = manager.adapter(spec["id"])
            for i, item in enumerate(job_items):
                if cancel.is_set():
                    break
                ids, limit = translation_engine.prepare(adapter, item["prompt"], max_tokens, item.get("source"))
                result = translation_engine.generate(adapter, ids, limit, temperature, top_p, cancel,
                                                     on_delta=lambda d, i=i: emit(("delta", i, d)))
                emit(("done", i, result))
        except ModelError as e:
            emit(("error", e.message))
        except Exception as e:
            logger.exception("Streaming translation failed")
            emit(("error", f"{type(e).__name__}: {e}"))
        finally:
            emit(None)

    manager.submit(job)
    return queue, cancel


def _run_blocking(job_items: List[dict], spec: dict, temperature: float, top_p: float, max_tokens: Optional[int]):
    def job():
        adapter = manager.adapter(spec["id"])
        out = []
        for item in job_items:
            ids, limit = translation_engine.prepare(adapter, item["prompt"], max_tokens, item.get("source"))
            out.append(translation_engine.generate(adapter, ids, limit, temperature, top_p))
        return out
    return manager.run(job)


def _sum_usage(results: List[dict]) -> dict:
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    return {k: sum(r["usage"][k] for r in results) for k in keys}


@app.post("/v1/chat/completions", tags=["Translation"])
async def chat_completions(req: ChatCompletionRequest):
    """OpenAI-compatible chat completions, served by translation models.

    Send the source text as the last user message plus `target_language` (and optionally `task`,
    `script`) via `extra_body`, or send a user message already in the model's format:
    `Translate the following text into Hindi:\\n\\n<text>`."""
    spec = _resolve_translation_model(req.model)
    users = [m for m in req.messages if m.role == "user"]
    if not users:
        raise ModelError("messages must contain a user message with the text to translate.", param="messages")
    content = _message_text(users[-1]).strip()
    if not content:
        raise ModelError("The user message is empty.", param="messages")
    if len(content) > MAX_TRANSLATION_CHARS:
        raise ModelError(f"Input is {len(content)} characters; the limit is {MAX_TRANSLATION_CHARS}.", param="messages")
    if req.target_language:
        target = translation_engine.target_spec(req.target_language, req.task or "translate", req.script)
        item = {"prompt": translation_engine.build_prompt(content, target), "source": content}
    else:
        target = translation_engine.parse_prompt(content)
        if target is None:
            raise ModelError("Set `target_language` (e.g. extra_body={'target_language': 'hi'}) or write the user message as "
                             "'Translate the following text into <Language>:\\n\\n<text>'. Translation models only follow that format.",
                             param="target_language", code="missing_target_language")
        item = {"prompt": content, "source": content.split("\n\n", 1)[-1]}
    temperature, top_p = _sampling(spec, req.temperature, req.top_p)
    max_tokens = req.max_completion_tokens or req.max_tokens

    await manager.ensure_loaded(spec["id"])
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    headers = {"X-Model": spec["id"], "X-Target-Language": target["code"]}

    if req.stream:
        include_usage = bool((req.stream_options or {}).get("include_usage"))
        queue, cancel = _run_streaming([item], spec, temperature, top_p, max_tokens)

        def chunk(delta: dict, finish: Optional[str] = None) -> dict:
            return {"id": completion_id, "object": "chat.completion.chunk", "created": created, "model": spec["id"],
                    "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}]}

        async def body():
            try:
                yield _sse(chunk({"role": "assistant", "content": ""}))
                while True:
                    msg = await queue.get()
                    if msg is None:
                        break
                    if msg[0] == "delta":
                        yield _sse(chunk({"content": msg[2]}))
                    elif msg[0] == "done":
                        result = msg[2]
                        yield _sse(chunk({}, "length" if result["finish_reason"] == "length" else "stop"))
                        if include_usage:
                            yield _sse({"id": completion_id, "object": "chat.completion.chunk", "created": created,
                                        "model": spec["id"], "choices": [], "usage": result["usage"]})
                    else:
                        yield _sse({"error": {"message": msg[1], "type": "server_error", "code": "generation_failed"}})
                yield b"data: [DONE]\n\n"
            finally:
                cancel.set()

        return StreamingResponse(body(), media_type="text/event-stream",
                                 headers={**headers, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    result = (await _run_blocking([item], spec, temperature, top_p, max_tokens))[0]
    headers["X-Generation-Time"] = str(result["stats"]["total_s"])
    return JSONResponse({
        "id": completion_id, "object": "chat.completion", "created": created, "model": spec["id"],
        "choices": [{"index": 0, "message": {"role": "assistant", "content": result["text"]},
                     "logprobs": None, "finish_reason": "length" if result["finish_reason"] == "length" else "stop"}],
        "usage": result["usage"],
        "system_fingerprint": f"{spec['id']}-{spec.get('quantization', 'default')}",
    }, headers=headers)


@app.post("/v1/translations", tags=["Translation"])
async def text_translations(req: TranslationRequest):
    """Translate or transliterate text into a target language (structured extension endpoint).

    Returns `{"object": "translation", "text", "data": [{"index", "text", "finish_reason"}], "usage"}`;
    with `stream=true`, server-sent `translation.chunk` events carry `delta` text per `index`."""
    texts = [req.input] if isinstance(req.input, str) else list(req.input)
    if not texts or len(texts) > 256:
        raise ModelError("input must be a string or a list of 1-256 strings.", param="input")
    texts = [t.strip() for t in texts]
    if any(not t for t in texts):
        raise ModelError("input must not contain empty strings.", param="input")
    total_chars = sum(len(t) for t in texts)
    if total_chars > MAX_TRANSLATION_CHARS:
        raise ModelError(f"input is {total_chars} characters; the limit is {MAX_TRANSLATION_CHARS}.", param="input")
    target = translation_engine.target_spec(req.target_language, req.task or "translate", req.script)
    spec = _resolve_translation_model(req.model)
    temperature, top_p = _sampling(spec, req.temperature, req.top_p)
    items = [{"prompt": translation_engine.build_prompt(t, target), "source": t} for t in texts]

    await manager.ensure_loaded(spec["id"])
    tr_id = f"tr_{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    meta = {"id": tr_id, "created": created, "model": spec["id"], "task": target["task"],
            "target_language": target["code"], "target_language_name": target["name"],
            "prompt_language": target["prompt_name"], "script": target["script"],
            "output_script": target["output_script"], "source_language": req.source_language}
    headers = {"X-Model": spec["id"], "X-Target-Language": target["code"]}

    if req.stream:
        queue, cancel = _run_streaming(items, spec, temperature, top_p, req.max_tokens)

        async def body():
            results: List[dict] = []
            try:
                while True:
                    msg = await queue.get()
                    if msg is None:
                        break
                    if msg[0] == "delta":
                        yield _sse({"object": "translation.chunk", "id": tr_id, "index": msg[1], "delta": msg[2]})
                    elif msg[0] == "done":
                        results.append(msg[2])
                        yield _sse({"object": "translation.chunk", "id": tr_id, "index": msg[1], "delta": "",
                                    "finish_reason": msg[2]["finish_reason"], "usage": msg[2]["usage"],
                                    "stats": msg[2]["stats"]})
                    else:
                        yield _sse({"error": {"message": msg[1], "type": "server_error", "code": "generation_failed"}})
                if results:
                    yield _sse({"object": "translation.done", **meta, "usage": _sum_usage(results)})
                yield b"data: [DONE]\n\n"
            finally:
                cancel.set()

        return StreamingResponse(body(), media_type="text/event-stream",
                                 headers={**headers, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    results = await _run_blocking(items, spec, temperature, top_p, req.max_tokens)
    total_s = round(sum(r["stats"]["total_s"] for r in results), 3)
    headers["X-Generation-Time"] = str(total_s)
    return JSONResponse({
        "object": "translation", **meta,
        "text": results[0]["text"] if len(results) == 1 else None,
        "data": [{"object": "translation.result", "index": i, "text": r["text"], "finish_reason": r["finish_reason"],
                  "usage": r["usage"], "stats": r["stats"]} for i, r in enumerate(results)],
        "usage": _sum_usage(results),
        "stats": {"total_s": total_s, "engine": results[0]["stats"]["engine"]},
    }, headers=headers)


@app.get("/v1/translations/languages", tags=["Translation"])
async def translation_languages():
    """Target languages (code, name, prompt name, script), tasks and output scripts."""
    cat = translation_engine.catalog()
    models = [s["id"] for s in list(manager.models.values()) if s["modality"] == "translation"]
    return {"default_model": manager.defaults.get("translation"), "models": models, **cat,
            "count": len(cat["languages"])}


# ----------------------------------------------------------------------------
# Saved files
# ----------------------------------------------------------------------------
@app.get("/v1/audio/files", tags=["Files"])
async def list_files(type: Optional[str] = Query(None, description="Filter: tts or asr"), limit: int = Query(500, ge=1, le=5000)):
    """Saved TTS audio and ASR transcripts, newest first."""
    items = _list_files()
    if type:
        items = [f for f in items if f["type"] == type.lower()]
    return items[:limit]


@app.get("/v1/audio/files/{file_id}", tags=["Files"])
async def get_file(file_id: str, audio: bool = Query(False, description="For transcripts: return the uploaded audio instead of the JSON record")):
    """Stream a saved TTS file, or return a saved transcript record."""
    _check_file_id(file_id)
    path = _tts_audio_path(file_id)
    if path:
        return FileResponse(path, media_type=_MEDIA_BY_EXT.get(path.suffix, "application/octet-stream"))
    record = _read_json(TRANSCRIPTS_DIR / f"{file_id}.json")
    if record is not None:
        if audio:
            upload = _upload_path(file_id)
            if not upload:
                raise ModelError("No audio was stored for this transcript.", status=404, code="file_not_found")
            return FileResponse(upload, media_type=_MEDIA_BY_EXT.get(upload.suffix, "application/octet-stream"))
        return record
    raise ModelError(f"File '{file_id}' not found.", status=404, code="file_not_found")


@app.get("/v1/audio/files/{file_id}/download", tags=["Files"])
async def download_file(file_id: str, format: str = Query("json", description="For transcripts: json, txt, srt or vtt")):
    """Download a saved file as an attachment."""
    _check_file_id(file_id)
    path = _tts_audio_path(file_id)
    if path:
        return FileResponse(path, filename=path.name, media_type=_MEDIA_BY_EXT.get(path.suffix, "application/octet-stream"))
    record = _read_json(TRANSCRIPTS_DIR / f"{file_id}.json")
    if record is None:
        raise ModelError(f"File '{file_id}' not found.", status=404, code="file_not_found")
    fmt = format.lower()
    if fmt in ("txt", "text"):
        body, ext = record.get("text", ""), "txt"
    elif fmt == "srt":
        body, ext = format_srt(record.get("segments", [])), "srt"
    elif fmt == "vtt":
        body, ext = format_vtt(record.get("segments", [])), "vtt"
    else:
        body, ext = json.dumps(record, indent=2, ensure_ascii=False), "json"
    return Response(body, media_type="application/json" if ext == "json" else "text/plain; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{file_id}.{ext}"'})


@app.delete("/v1/audio/files/{file_id}", tags=["Files"])
async def delete_file(file_id: str):
    """Delete a saved file, its metadata and (for transcripts) the stored upload."""
    _check_file_id(file_id)
    deleted = False
    for directory in (GENERATED_DIR, TRANSCRIPTS_DIR, UPLOADS_DIR):
        for p in directory.glob(f"{file_id}.*"):
            if p.stem == file_id and p.is_file():
                p.unlink(missing_ok=True)
                deleted = True
    if not deleted:
        raise ModelError(f"File '{file_id}' not found.", status=404, code="file_not_found")
    return {"id": file_id, "object": "file", "deleted": True, "status": "deleted"}


# ----------------------------------------------------------------------------
# Models: OpenAI listing + lifecycle management
# ----------------------------------------------------------------------------
class RegisterRequest(BaseModel):
    repo_id: str = Field(..., description="Hugging Face repository id, e.g. mlx-community/whisper-large-v3-mlx")
    modality: str = Field(..., description=f"One of: {', '.join(MODALITIES)}")
    id: Optional[str] = Field(default=None, description="Model alias used in API calls; derived from repo_id when omitted")
    backend: Optional[str] = Field(default="auto", description="mlx, transformers, diffusers or auto")
    quantization: Optional[str] = Field(default=None, description="4bit, 8bit, bf16, fp16, fp32 or default")
    adapter: Optional[str] = Field(default=None, description="Engine adapter; auto-detected when omitted")
    context_length: Optional[int] = None
    chat_template: Optional[str] = None
    default_params: Optional[Dict[str, Any]] = None
    description: Optional[str] = None
    aliases: Optional[List[str]] = None
    overwrite: Optional[bool] = False


class SettingsRequest(BaseModel):
    hf_token: Optional[str] = Field(default=None, description="Hugging Face token; held in memory only")
    max_loaded_models: Optional[int] = Field(default=None, ge=1, le=16)
    min_free_memory_gb: Optional[float] = Field(default=None, ge=0)
    idle_unload_minutes: Optional[float] = Field(default=None, ge=0)
    auto_download: Optional[bool] = None


@app.get("/v1/models", tags=["Models"])
async def list_models(modality: Optional[str] = Query(None), include_aliases: bool = Query(True)):
    """OpenAI model list, extended with modality, backend, repo_id, status and size_mb."""
    data = [m for m in manager.list_models() if not modality or m["modality"] == modality]
    if include_aliases:
        by_id = {m["id"]: m for m in data}
        for alias, target in manager.alias_table().items():
            if target in by_id and alias not in by_id:
                t = by_id[target]
                data.append({
                    "id": alias, "object": "model", "created": t["created"], "owned_by": "openai-compatible",
                    "alias_of": target, "repo_id": t["repo_id"], "modality": t["modality"], "backend": t["backend"],
                    "status": t["status"], "size_mb": t["size_mb"],
                })
    return {"object": "list", "data": data}


@app.post("/v1/models/register", tags=["Models"])
async def register_model(req: RegisterRequest):
    """Add a Hugging Face model to the registry (persisted to config/models.json)."""
    payload = req.model_dump(exclude_none=True)
    try:    # best effort: remember the remote size so status and progress are accurate
        payload["remote_size_bytes"] = await asyncio.get_running_loop().run_in_executor(
            None, manager._remote_size, req.repo_id.strip())
    except Exception:
        pass
    spec = manager.register(payload)
    return manager.public_model(spec)


@app.get("/v1/models/recommended", tags=["Models"])
async def recommended_models():
    """Tested model packs for one-click registration."""
    return {"object": "list", "data": manager.recommended()}


@app.get("/v1/models/tasks", tags=["Models"])
async def list_tasks():
    return {"object": "list", "data": manager.list_tasks()}


@app.get("/v1/models/tasks/{task_id}", tags=["Models"])
async def get_task(task_id: str):
    """Download / load progress: status is in_progress, completed or failed."""
    return manager.get_task(task_id)


@app.get("/v1/models/{model_id}", tags=["Models"])
async def get_model(model_id: str):
    return manager.public_model(manager.resolve(model_id))


@app.post("/v1/models/{model_id}/download", tags=["Models"])
async def download_model(model_id: str):
    """Start a background download from the Hugging Face Hub."""
    task = manager.start_download(model_id)
    return {"task_id": task["task_id"], "model_id": task["model_id"],
            "status": "downloading" if task["status"] == "in_progress" else task["status"]}


@app.post("/v1/models/{model_id}/load", tags=["Models"])
async def load_model(model_id: str):
    """Load weights into memory (downloads first when auto_download is on)."""
    t0 = time.time()
    spec = await manager.ensure_loaded(model_id)
    return {**manager.public_model(spec), "load_seconds": round(time.time() - t0, 2)}


@app.post("/v1/models/{model_id}/unload", tags=["Models"])
async def unload_model(model_id: str):
    """Free the model's memory and clear MLX / MPS caches."""
    spec = manager.resolve(model_id)
    was_loaded = await manager.unload(spec["id"])
    return {**manager.public_model(spec), "unloaded": was_loaded}


@app.post("/v1/models/{model_id}/default", tags=["Models"])
async def set_default_model(model_id: str):
    """Make this model the default for its modality (and the target of tts-1 / whisper-1)."""
    spec = manager.set_default(model_id)
    return {**manager.public_model(spec), "defaults": dict(manager.defaults)}


@app.delete("/v1/models/{model_id}", tags=["Models"])
async def delete_model(model_id: str, delete_files: bool = Query(False, description="Also remove downloaded weights from disk")):
    """De-register a model; optionally delete its cached weights."""
    spec = manager.resolve(model_id)
    await manager.unload(spec["id"])
    return await asyncio.get_running_loop().run_in_executor(None, manager.unregister, spec["id"], delete_files)


@app.get("/v1/hf/inspect", tags=["Models"])
async def hf_inspect(repo_id: str = Query(..., description="Hugging Face repository id")):
    """Look up a repository on the Hub and suggest modality, backend and quantization."""
    return await asyncio.get_running_loop().run_in_executor(None, manager.inspect_repo, repo_id)


# ----------------------------------------------------------------------------
# System
# ----------------------------------------------------------------------------
@app.get("/v1/system/status", tags=["System"])
async def system_status():
    """Unified memory, MLX / MPS allocation, loaded models, disk cache and device capability."""
    status = await asyncio.get_running_loop().run_in_executor(None, manager.system_status)
    status.update(version=VERSION, phase=1, supported_modalities=list(SUPPORTED_MODALITIES), ffmpeg=has_ffmpeg())
    return status


@app.get("/v1/system/settings", tags=["System"])
async def get_settings():
    return manager.public_settings()


@app.post("/v1/system/settings", tags=["System"])
async def update_settings(req: SettingsRequest):
    return manager.update_settings(req.model_dump(exclude_unset=True))


@app.get("/health", tags=["System"])
async def health():
    loaded = manager.loaded_ids()
    adapters = {manager.models[m].get("adapter") for m in loaded if m in manager.models}
    try:
        import torch
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    except Exception:
        device = "cpu"
    return {
        "status": "ok", "version": VERSION, "phase": 1, "device": device,
        "models": {
            "tts_mlx": "indic-speak-mlx" in adapters,
            "tts_torch": "indic-speak-torch" in adapters,
            "asr": any(manager.models[m]["modality"] == "asr" for m in loaded if m in manager.models),
            "translation": any(manager.models[m]["modality"] == "translation" for m in loaded if m in manager.models),
        },
        "loaded_models": loaded,
        "defaults": dict(manager.defaults),
        "asr": {
            "auto_route": asr_router.describe(),
            "models": [{"id": m["id"], "status": m["status"], "backend": m["backend"]}
                       for m in manager.list_models() if m["modality"] == "asr"],
            "jobs": asr_jobs.counts(),
            "live_sessions": live_sessions.active,
        },
        "sample_rates": {"tts": TTS_SR, "asr": ASR_SR},
    }


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
@app.head("/", include_in_schema=False)
@app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
@app.head("/ui", include_in_schema=False)
async def serve_ui():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(index, media_type="text/html", headers={"Cache-Control": "no-cache"})
    return HTMLResponse("<h2>API is running. UI not found at static/index.html</h2>")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")), reload=False)
