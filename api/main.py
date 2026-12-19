"""Single-process ASR demo API. No model or request audio is downloaded or stored.

Run: python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
For a public service, enforce shared rate/body limits at the trusted ingress too.
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
import io
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Protocol

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_FILE_BYTES + 64 * 1024
MAX_SECONDS = 30
SAMPLE_RATE = 16000


class Engine(Protocol):
    model_id: str
    label: str

    def transcribe(self, waveform: np.ndarray) -> str: ...


class LocalEngine:
    def __init__(self, configuration: dict):
        import torch
        from transformers import AutoConfig, AutoModelForSpeechSeq2Seq, AutoProcessor

        self.torch = torch
        self.model_id = str(configuration["model_id"])
        self.label = str(configuration["label"])
        if not configuration.get("model_revision") or str(configuration["model_revision"]).startswith("REPLACE_"):
            raise ValueError("Champion needs immutable model_revision provenance")
        checkpoint = Path(configuration["checkpoint_path"])
        if not checkpoint.is_absolute():
            checkpoint = ROOT / checkpoint
        if not checkpoint.is_dir():
            raise ValueError("Champion checkpoint directory does not exist")
        options = {"local_files_only": True, "trust_remote_code": False}
        model_config = AutoConfig.from_pretrained(str(checkpoint), **options)
        if model_config.model_type not in {"whisper", "moonshine"}:
            raise ValueError("Champion must be a supported Whisper or Moonshine checkpoint")
        self.processor = AutoProcessor.from_pretrained(str(checkpoint), **options)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(str(checkpoint), use_safetensors=True, **options)
        if sum(parameter.numel() for parameter in self.model.parameters()) >= 50_000_000:
            raise ValueError("Champion exceeds the 50M parameter cap")
        self.device = os.environ.get("ASR_DEVICE", "cpu")
        self.model.to(self.device).eval()
        self.is_multilingual_whisper = model_config.model_type == "whisper" and bool(
            getattr(self.model.generation_config, "is_multilingual",
                    getattr(model_config, "is_multilingual", False))
        )

    def transcribe(self, waveform: np.ndarray) -> str:
        inputs = self.processor(waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        inputs = inputs.to(self.device)
        settings = {"max_new_tokens": 256, "do_sample": False}
        if self.is_multilingual_whisper:
            settings["task"] = "transcribe"
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **settings)
        return self.processor.batch_decode(output, skip_special_tokens=True)[0].strip()


def load_engine() -> Engine | None:
    path = Path(os.environ.get("CHAMPION_CONFIG", str(ROOT / "config/champion.json")))
    if not path.is_file():
        return None
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("status") != "ready":
        return None
    return LocalEngine(config)


class RateLimit:
    """Bounded, in-memory admission control for one API process."""
    def __init__(self, limit: int = 5):
        self.limit = limit
        self.clients: OrderedDict[str, deque] = OrderedDict()

    def accept(self, key: str) -> bool:
        now = time.monotonic()
        history = self.clients.setdefault(key, deque())
        self.clients.move_to_end(key)
        while history and history[0] <= now - 60:
            history.popleft()
        if len(history) >= self.limit:
            return False
        history.append(now)
        while len(self.clients) > 1024:
            self.clients.popitem(last=False)
        return True


class BodyLimitMiddleware:
    """Bound request bodies before the multipart parser can spool uploads."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") != "/api/transcribe":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        try:
            declared = int(headers.get(b"content-length", b"0"))
        except ValueError:
            declared = MAX_REQUEST_BYTES + 1
        if declared > MAX_REQUEST_BYTES:
            return await JSONResponse({"detail": "Audio must be 5 MB or smaller."}, status_code=413)(scope, receive, send)
        chunks, total = [], 0
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunk = event.get("body", b"")
            total += len(chunk)
            if total > MAX_REQUEST_BYTES:
                return await JSONResponse({"detail": "Audio must be 5 MB or smaller."}, status_code=413)(scope, receive, send)
            chunks.append(chunk)
            if not event.get("more_body"):
                break
        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": b"".join(chunks), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def decode_audio(data: bytes) -> np.ndarray:
    try:
        with sf.SoundFile(io.BytesIO(data)) as audio:
            if audio.frames / audio.samplerate > MAX_SECONDS:
                raise HTTPException(422, "Keep your recording to 30 seconds or less.")
            if audio.samplerate == SAMPLE_RATE and audio.channels == 1:
                waveform = audio.read(frames=SAMPLE_RATE * MAX_SECONDS + 1, dtype="float32")
                return check_waveform(waveform)
    except HTTPException:
        raise
    except (sf.LibsndfileError, ValueError, TypeError):
        pass
    executable = shutil.which("ffmpeg")
    if not executable:
        raise HTTPException(422, "This server currently accepts 16 kHz mono WAV. Browser audio needs FFmpeg enabled on the server.")
    try:
        result = subprocess.run(
            [executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "pipe", "-i", "pipe:0",
             "-map", "0:a:0", "-vn", "-t", "31", "-ac", "1", "-ar", str(SAMPLE_RATE),
             "-f", "f32le", "pipe:1"],
            input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=15, check=True,
        )
        return check_waveform(np.frombuffer(result.stdout, dtype="<f4"))
    except (subprocess.SubprocessError, ValueError):
        raise HTTPException(422, "Could not read this audio. Try a WAV, MP3, M4A or WebM recording.") from None


def check_waveform(waveform: np.ndarray) -> np.ndarray:
    if len(waveform) == 0 or not np.isfinite(waveform).all():
        raise HTTPException(422, "This audio is empty or damaged. Try another recording.")
    if len(waveform) > SAMPLE_RATE * MAX_SECONDS:
        raise HTTPException(422, "Keep your recording to 30 seconds or less.")
    return waveform


def create_app(engine: Engine | None = None, *, initialize_model: bool = True,
               static_directory: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if application.state.engine is None and initialize_model:
            try:
                application.state.engine = await run_in_threadpool(load_engine)
            except Exception:
                # Do not expose local paths, submitted media or model internals to clients/logs.
                logging.getLogger("api").error("Champion failed to initialize; API remains unavailable.")
        yield

    app = FastAPI(title="Singlish ASR demo", lifespan=lifespan)
    app.state.engine = engine
    app.state.busy = False
    app.state.limiter = RateLimit()
    app.add_middleware(BodyLimitMiddleware)

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "model_ready": app.state.engine is not None}

    @app.get("/api/model")
    async def model():
        current = app.state.engine
        return {"status": "ready" if current else "unavailable",
                "id": current.model_id if current else None,
                "label": current.label if current else "Fine-tune not published yet",
                "max_duration_seconds": MAX_SECONDS, "max_file_bytes": MAX_FILE_BYTES}

    @app.post("/api/transcribe")
    async def transcribe(request: Request, file: UploadFile = File(...)):
        try:
            if app.state.engine is None:
                raise HTTPException(503, "The fine-tuned model is not available yet. Please try again after it is published.")
            client = request.client.host if request.client else "unknown"
            if not app.state.limiter.accept(client):
                raise HTTPException(429, "Too many recordings. Please wait a minute and try again.", headers={"Retry-After": "60"})
            # Event-loop state mutation happens before any await, so admission is atomic
            # within the documented single-process deployment.
            if app.state.busy:
                raise HTTPException(429, "Someone else is transcribing. Please try again shortly.", headers={"Retry-After": "3"})
            app.state.busy = True
            try:
                chunks, total = [], 0
                while chunk := await file.read(64 * 1024):
                    total += len(chunk)
                    if total > MAX_FILE_BYTES:
                        raise HTTPException(413, "Audio must be 5 MB or smaller.")
                    chunks.append(chunk)
                waveform = await run_in_threadpool(decode_audio, b"".join(chunks))
                started = time.perf_counter()
                try:
                    text = await run_in_threadpool(app.state.engine.transcribe, waveform)
                except Exception:
                    raise HTTPException(503, "Transcription failed. Please try another recording or try again shortly.") from None
                return {"text": text, "model_id": app.state.engine.model_id,
                        "duration_seconds": round(len(waveform) / SAMPLE_RATE, 3),
                        "inference_ms": round((time.perf_counter() - started) * 1000, 1)}
            finally:
                app.state.busy = False
        finally:
            await file.close()

    public_directory = static_directory if static_directory is not None else ROOT / "web/dist"
    if public_directory.is_dir():
        # Mount only the built public client, after API routes; never the repo root.
        app.mount("/", StaticFiles(directory=public_directory, html=True), name="web")
    return app


app = create_app()
