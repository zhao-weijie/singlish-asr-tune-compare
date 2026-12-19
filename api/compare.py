"""Serve two local ASR checkpoints concurrently through the existing demo app."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import time

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
import numpy as np

from api.main import (
    BodyLimitMiddleware, Engine, LocalEngine, MAX_FILE_BYTES, MAX_SECONDS, ROOT,
    SAMPLE_RATE, RateLimit, create_app as create_baseline_app, decode_audio,
)


class CompareBodyLimitMiddleware:
    """Apply the baseline upload body limit to the additional comparison route."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") != "/api/compare":
            return await self.app(scope, receive, send)

        async def original_route(_scope, replay, response):
            await self.app(scope, replay, response)

        await BodyLimitMiddleware(original_route)({**scope, "path": "/api/transcribe"}, receive, send)


def load_candidate() -> Engine | None:
    path = Path(os.environ.get("CANDIDATE_CONFIG", str(ROOT / "config/candidate.json")))
    if not path.is_file():
        return None
    configuration = json.loads(path.read_text(encoding="utf-8"))
    if configuration.get("status") != "ready":
        return None
    return LocalEngine(configuration)


def configure_cpu_threads() -> None:
    """Budget two Torch intra-op threads per simultaneously running model by default."""
    threads = int(os.environ.get("ASR_THREADS_PER_MODEL", "2"))
    if not 1 <= threads <= 8:
        raise ValueError("ASR_THREADS_PER_MODEL must be between 1 and 8")
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    try:
        import torch
    except ImportError:
        # The baseline app supports an unavailable-model state without Torch.
        return
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # This setting is initialized once per process, including repeated lifespans in tests.
        pass


def timed_transcription(engine: Engine, waveform: np.ndarray) -> dict:
    start = time.perf_counter()
    text = engine.transcribe(waveform)
    return {"text": text, "model_id": engine.model_id,
            "inference_ms": round((time.perf_counter() - start) * 1000, 1)}


def describe(engine: Engine | None) -> dict | None:
    return {"id": engine.model_id, "label": engine.label} if engine is not None else None


def create_app(baseline: Engine | None = None, candidate: Engine | None = None, *,
               initialize_model: bool = True, static_directory: Path | None = None) -> FastAPI:
    app = create_baseline_app(baseline, initialize_model=initialize_model, static_directory=static_directory)
    app.state.candidate = candidate
    app.state.compare_limiter = RateLimit(limit=20)
    app.add_middleware(CompareBodyLimitMiddleware)
    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if initialize_model:
            await run_in_threadpool(configure_cpu_threads)
        async with original_lifespan(application):
            if application.state.candidate is None and initialize_model:
                try:
                    application.state.candidate = await run_in_threadpool(load_candidate)
                except Exception:
                    logging.getLogger("api").error("Candidate failed to initialize; comparison remains unavailable.")
            if (application.state.engine is not None and application.state.candidate is not None
                    and application.state.engine.model_id == application.state.candidate.model_id):
                logging.getLogger("api").error("Comparison requires distinct model IDs.")
                application.state.candidate = None
            yield

    app.router.lifespan_context = lifespan

    # The baseline factory already mounts the frontend catch-all. Keep that mount last.
    static_mount = next((route for route in app.router.routes if route.name == "web"), None)
    if static_mount is not None:
        app.router.routes.remove(static_mount)

    @app.get("/api/comparison")
    async def comparison():
        baseline = describe(app.state.engine)
        candidate = describe(app.state.candidate)
        return {"ready": baseline is not None and candidate is not None,
                "baseline": baseline, "candidate": candidate,
                "max_duration_seconds": MAX_SECONDS, "max_file_bytes": MAX_FILE_BYTES}

    @app.post("/api/compare")
    async def compare(request: Request, file: UploadFile = File(...)):
        try:
            baseline = app.state.engine
            candidate = app.state.candidate
            if baseline is None:
                raise HTTPException(503, "The baseline model is not available yet.")
            # Share admission with /api/transcribe so the baseline cannot be used by two requests.
            if app.state.busy:
                raise HTTPException(429, "Someone else is transcribing. Please try again shortly.",
                                    headers={"Retry-After": "3"})
            client = request.client.host if request.client else "unknown"
            if not app.state.compare_limiter.accept(client):
                raise HTTPException(429, "Too many recordings. Please wait a minute and try again.",
                                    headers={"Retry-After": "60"})
            app.state.busy = True
            inference = None
            try:
                encoded = await file.read(MAX_FILE_BYTES + 1)
                if len(encoded) > MAX_FILE_BYTES:
                    raise HTTPException(413, "Audio must be 5 MB or smaller.")
                waveform = await run_in_threadpool(decode_audio, encoded)
                jobs = [run_in_threadpool(timed_transcription, baseline, waveform)]
                if candidate is not None:
                    jobs.append(run_in_threadpool(timed_transcription, candidate, waveform))
                inference = asyncio.gather(*jobs, return_exceptions=True)
                results = await asyncio.shield(inference)
                if any(isinstance(result, BaseException) for result in results):
                    raise HTTPException(503, "Comparison failed. Please try another recording or try again shortly.")
                return {"baseline": results[0], "candidate": results[1] if candidate is not None else None,
                        "duration_seconds": round(len(waveform) / SAMPLE_RATE, 3)}
            finally:
                if inference is not None and not inference.done():
                    # A disconnected client must not free the slot until both inference workers finish.
                    inference.add_done_callback(lambda _: setattr(app.state, "busy", False))
                else:
                    app.state.busy = False
        finally:
            await file.close()

    if static_mount is not None:
        app.router.routes.append(static_mount)
    return app


app = create_app()
