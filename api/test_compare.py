"""The comparison contract is tested with injected engines and consent-free audio fixtures."""

from concurrent.futures import ThreadPoolExecutor
import json
import threading

from fastapi.testclient import TestClient
import numpy as np

from api.compare import create_app, load_candidate
from api.main import MAX_FILE_BYTES
from api.test_api import wav


class Engine:
    def __init__(self, name, transcribe=None):
        self.model_id = name
        self.label = f"Model {name}"
        self.call = transcribe

    def transcribe(self, waveform):
        assert waveform.dtype == np.float32
        if self.call:
            self.call(waveform)
        return f"{self.model_id} transcript"


def upload(api, route="/api/compare", content=None):
    return api.post(route, files={"file": ("voice.wav", wav() if content is None else content, "audio/wav")})


def client(baseline=None, candidate=None):
    return TestClient(create_app(baseline, candidate, initialize_model=False))


def test_baseline_only_remains_available():
    with client(Engine("base")) as api:
        assert api.get("/api/health").json()["model_ready"] is True
        assert api.get("/api/model").json()["id"] == "base"
        status = api.get("/api/comparison").json()
        assert status["ready"] is False
        assert status["baseline"] == {"id": "base", "label": "Model base"}
        assert status["candidate"] is None
        for _ in range(8):
            response = upload(api)
            assert response.status_code == 200
            assert response.json()["baseline"]["text"] == "base transcript"
            assert response.json()["candidate"] is None
        assert upload(api, "/api/transcribe").json()["text"] == "base transcript"


def test_unavailable_baseline_never_uses_candidate_as_fallback():
    with client(candidate=Engine("candidate")) as api:
        assert api.get("/api/comparison").json()["ready"] is False
        assert api.get("/api/health").json()["model_ready"] is False
        assert upload(api).status_code == 503
        assert upload(api, "/api/transcribe").status_code == 503


def test_distinct_models_run_concurrently_on_the_same_audio():
    barrier = threading.Barrier(2, timeout=4)
    waveforms = []

    def synchronized(waveform):
        waveforms.append(waveform)
        barrier.wait()

    with client(Engine("base", synchronized), Engine("candidate", synchronized)) as api:
        status = api.get("/api/comparison").json()
        assert status["ready"] is True
        assert status["candidate"] == {"id": "candidate", "label": "Model candidate"}
        response = upload(api)
        assert response.status_code == 200
        result = response.json()
        assert result["duration_seconds"] == 1.0
        for name in ("baseline", "candidate"):
            model_id = "base" if name == "baseline" else "candidate"
            assert result[name]["model_id"] == model_id
            assert result[name]["text"] == f"{model_id} transcript"
            assert result[name]["inference_ms"] >= 0
        assert len(waveforms) == 2
        assert waveforms[0] is waveforms[1]


def test_busy_pair_blocks_single_and_other_pair_requests():
    started = threading.Event()
    release = threading.Event()

    def blocked(_waveform):
        started.set()
        if not release.wait(timeout=5):
            raise TimeoutError("fixture timed out")

    with client(Engine("base", blocked), Engine("candidate", blocked)) as api:
        with ThreadPoolExecutor(max_workers=1) as worker:
            first = worker.submit(upload, api)
            try:
                assert started.wait(timeout=3)
                for route in ("/api/compare", "/api/transcribe"):
                    response = upload(api, route)
                    assert response.status_code == 429
                    assert response.headers["Retry-After"] == "3"
            finally:
                release.set()
            assert first.result(timeout=4).status_code == 200
        assert upload(api).status_code == 200


def test_failure_waits_for_other_model_and_redacts_details():
    started = threading.Event()
    release = threading.Event()

    def broken(_waveform):
        raise RuntimeError("private checkpoint internals")

    def blocked(_waveform):
        started.set()
        if not release.wait(timeout=5):
            raise TimeoutError("fixture timed out")

    with client(Engine("base", broken), Engine("candidate", blocked)) as api:
        with ThreadPoolExecutor(max_workers=1) as worker:
            first = worker.submit(upload, api)
            try:
                assert started.wait(timeout=3)
                assert not first.done()
                assert upload(api).status_code == 429
            finally:
                release.set()
            response = first.result(timeout=4)
            assert response.status_code == 503
            assert "private" not in response.text
        assert api.app.state.busy is False


def test_comparison_limits_and_rate_budget():
    with client(Engine("base"), Engine("candidate")) as api:
        assert upload(api, content=b"x" * (MAX_FILE_BYTES + 1)).status_code == 413
        assert upload(api, content=wav(30.1)).status_code == 422
        assert upload(api, content=b"").status_code == 422
        assert api.app.state.busy is False

        def stream():
            for _ in range(6):
                yield b"x" * (1024 * 1024)

        response = api.post("/api/compare", content=stream(), headers={"Content-Type": "application/octet-stream"})
        assert response.status_code == 413

    with client(Engine("base"), Engine("candidate")) as api:
        for _ in range(20):
            assert upload(api).status_code == 200
        response = upload(api)
        assert response.status_code == 429
        assert response.headers["Retry-After"] == "60"


def test_static_frontend_and_comparison_api_share_app(tmp_path):
    public = tmp_path / "dist"
    public.mkdir()
    (public / "index.html").write_text("<h1>Public comparison</h1>")
    (tmp_path / "candidate.json").write_text("private configuration")
    application = create_app(Engine("base"), Engine("candidate"), initialize_model=False, static_directory=public)
    with TestClient(application) as api:
        assert "Public comparison" in api.get("/").text
        assert api.get("/api/comparison").json()["ready"] is True
        assert upload(api).status_code == 200
        assert api.get("/candidate.json").status_code == 404
        assert api.get("/.arena-private/evaluation-blind.jsonl").status_code == 404


def test_duplicate_model_ids_are_not_advertised_as_comparison():
    with client(Engine("base"), Engine("base")) as api:
        assert api.get("/api/comparison").json()["ready"] is False
        response = upload(api)
        assert response.status_code == 200
        assert response.json()["candidate"] is None
        assert upload(api, "/api/transcribe").status_code == 200


def test_candidate_config_uses_existing_engine_loader(monkeypatch, tmp_path):
    path = tmp_path / "candidate.json"
    monkeypatch.setenv("CANDIDATE_CONFIG", str(path))
    assert load_candidate() is None
    path.write_text(json.dumps({"status": "pending"}))
    assert load_candidate() is None
    config = {"status": "ready", "model_id": "candidate", "label": "Fine-tune",
              "model_revision": "checkpoint-sha256", "checkpoint_path": "local/checkpoint"}
    path.write_text(json.dumps(config))
    monkeypatch.setattr("api.compare.LocalEngine", lambda actual: actual)
    assert load_candidate() == config
