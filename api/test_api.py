"""Request-path tests use an injected engine; they do not claim model accuracy."""
import io
from contextlib import nullcontext
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

from api.main import create_app, decode_audio, LocalEngine, MAX_FILE_BYTES


class FakeEngine:
    model_id = "test-only-engine"
    label = "Test engine"

    def transcribe(self, waveform):
        assert waveform.dtype == np.float32
        return "Can lah, let's go makan."


def wav(seconds=1):
    output = io.BytesIO()
    sf.write(output, np.zeros(int(16000 * seconds), dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
    return output.getvalue()


def client(engine=True):
    return TestClient(create_app(FakeEngine() if engine else None, initialize_model=False))


def test_unpublished_model_is_honest_503():
    with client(False) as api:
        assert api.get("/api/health").json() == {"status": "ok", "model_ready": False}
        assert api.get("/api/model").json()["status"] == "unavailable"
        response = api.post("/api/transcribe", files={"file": ("voice.wav", wav(), "audio/wav")})
        assert response.status_code == 503


def test_valid_audio_returns_contract():
    with client() as api:
        assert api.get("/api/model").json()["id"] == "test-only-engine"
        response = api.post("/api/transcribe", files={"file": ("voice.wav", wav(), "audio/wav")})
        assert response.status_code == 200
        result = response.json()
        assert result["text"] == "Can lah, let's go makan."
        assert result["model_id"] == "test-only-engine"
        assert result["duration_seconds"] == 1.0
        assert result["inference_ms"] >= 0


def test_invalid_audio_and_empty_audio_rejected():
    with client() as api:
        for content in [b"", b"not a recording"]:
            assert api.post("/api/transcribe", files={"file": ("voice.wav", content)}).status_code == 422
        assert api.app.state.busy is False


def test_too_long_audio_is_rejected_without_truncation():
    with client() as api:
        response = api.post("/api/transcribe", files={"file": ("voice.wav", wav(30.1))})
        assert response.status_code == 422
        assert "30 seconds" in response.json()["detail"]


def test_file_larger_than_limit_rejected():
    with client() as api:
        response = api.post("/api/transcribe", files={"file": ("voice.wav", b"x" * (MAX_FILE_BYTES + 1))})
        assert response.status_code == 413


def test_streaming_request_limit_without_content_length():
    with client() as api:
        def chunks():
            for _ in range(6):
                yield b"x" * (1024 * 1024)
        response = api.post("/api/transcribe", content=chunks(), headers={"Content-Type": "application/octet-stream"})
        assert response.status_code == 413


def test_busy_worker_rejects_immediately():
    with client() as api:
        api.app.state.busy = True
        response = api.post("/api/transcribe", files={"file": ("voice.wav", wav())})
        assert response.status_code == 429
        assert response.headers["Retry-After"] == "3"


def test_rate_limit():
    with client() as api:
        for _ in range(5):
            assert api.post("/api/transcribe", files={"file": ("voice.wav", wav())}).status_code == 200
        response = api.post("/api/transcribe", files={"file": ("voice.wav", wav())})
        assert response.status_code == 429
        assert response.headers["Retry-After"] == "60"


def test_engine_failure_is_redacted_and_slot_released():
    class Broken(FakeEngine):
        def transcribe(self, waveform):
            raise RuntimeError("private model details")
    application = create_app(Broken(), initialize_model=False)
    with TestClient(application) as api:
        response = api.post("/api/transcribe", files={"file": ("voice.wav", wav())})
        assert response.status_code == 503
        assert "private" not in response.text
        assert application.state.busy is False


def test_built_client_served_without_exposing_other_files(tmp_path):
    public = tmp_path / "dist"
    public.mkdir()
    (public / "index.html").write_text("<h1>Public Singlish demo</h1>")
    (tmp_path / "champion.json").write_text("private checkpoint configuration")
    with TestClient(create_app(initialize_model=False, static_directory=public)) as api:
        assert "Public Singlish demo" in api.get("/").text
        assert api.get("/api/model").json()["status"] == "unavailable"
        assert api.get("/champion.json").status_code == 404
        assert api.get("/.arena-private/curation/evaluation-blind.jsonl").status_code == 404


def test_english_only_generation_does_not_force_multilingual_task():
    settings = []

    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        def __call__(self, waveform, **kwargs):
            return Inputs(input_features="features")

        def batch_decode(self, output, **kwargs):
            return ["sample transcript"]

    engine = LocalEngine.__new__(LocalEngine)
    engine.torch = SimpleNamespace(inference_mode=nullcontext)
    engine.processor = Processor()
    engine.device = "cpu"
    engine.model = SimpleNamespace(generate=lambda **kwargs: settings.append(kwargs))
    engine.is_multilingual_whisper = False
    engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert "task" not in settings[-1]
    engine.is_multilingual_whisper = True
    engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert settings[-1]["task"] == "transcribe"


def test_resampling_uses_bounded_ffmpeg_and_direct_wav_skips_it(monkeypatch):
    calls = []
    monkeypatch.setattr("api.main.shutil.which", lambda name: "ffmpeg")

    def run(arguments, **kwargs):
        calls.append((arguments, kwargs))
        return SimpleNamespace(stdout=np.zeros(16000, dtype="<f4").tobytes())

    monkeypatch.setattr("api.main.subprocess.run", run)
    assert len(decode_audio(wav())) == 16000
    assert not calls
    other = io.BytesIO()
    sf.write(other, np.zeros(44100, dtype=np.float32), 44100, format="WAV")
    assert len(decode_audio(other.getvalue())) == 16000
    arguments, options = calls[0]
    assert arguments[arguments.index("-ar") + 1] == "16000"
    assert arguments[arguments.index("-protocol_whitelist") + 1] == "pipe"
    assert arguments[arguments.index("-t") + 1] == "31"
    assert options["timeout"] == 15
