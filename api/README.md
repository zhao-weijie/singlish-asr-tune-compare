# Demo inference API

Run from the repository root:

```powershell
uv run --locked uvicorn api.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

If `web/dist` exists at startup, the same app serves that directory at `/`.
API routes take precedence. No dataset, checkpoint, configuration or repository
directory is mounted as static content.

`GET /api/health` reports process health and `model_ready`. `GET /api/model`
reports `ready` or `unavailable`, the selected model ID/label and upload limits.
`POST /api/transcribe` accepts multipart field `file` and returns `text`,
`model_id`, `duration_seconds` and `inference_ms`.

For baseline/candidate comparison, run `api.compare:app` with the same uv command.
It retains the single-model routes and adds `GET /api/comparison` and multipart
`POST /api/compare`. Set `CANDIDATE_CONFIG` to a local candidate manifest (default
`config/candidate.json`). Comparison returns separate baseline/candidate texts,
IDs and timings; an absent candidate returns `candidate: null`. Both routes
share one admission slot. Comparison permits 20 requests per client per minute
to support cumulative live recording updates, running the two models concurrently.

Copy `config/champion.example.json` to the ignored `config/champion.json`,
then set the actual promoted local checkpoint path, immutable provenance ID and
`status: ready`. `CHAMPION_CONFIG` overrides the configuration path. A missing,
pending or unloadable winner remains explicitly unavailable; transcription
returns 503. There is no fallback model or fabricated transcription.

## Audio and execution limits

- Maximum uploaded file: 5 MiB; bounded whole multipart request: 5 MiB +64 KiB.
- Maximum decoded duration: 30 seconds; longer input is rejected, not shortened.
- Native 16 kHz mono audio that SoundFile can decode uses its direct path.
- Other sample rates, stereo and browser WebM/M4A/MP3 require system FFmpeg.
  For example, a 44.1 kHz WAV is resampled by FFmpeg; it is rejected with a
  recoverable 422 response if FFmpeg is unavailable.
- FFmpeg accepts pipe input/output only, produces mono 16 kHz float audio,
  stops at 31 seconds to detect overlong input, and has a 15-second timeout.
  It cannot follow nested file or network URLs through the protocol whitelist.
- One transcription runs at a time in the documented single-process deployment;
  a busy request receives 429. Requests are limited to five per client IP per
  minute with a bounded in-memory table. Use trusted ingress limits for a public
  deployment; this process-local limiter is not a distributed abuse-control service.
- Uploaded audio and transcript output are not persisted or logged by this app.
  Disable access logs and review hosting-provider logs separately.

Inference imports Torch/Transformers only when a ready champion is configured.
For local CPU inference, install these in addition to the core API dependencies:

```powershell
uv sync --locked --extra inference
uv run --locked --extra inference uvicorn api.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

The existing Linux CUDA wheelhouse is a separate deployment option; its Linux
binaries cannot be installed on this Windows development host.

Only local safetensors checkpoints of type `whisper` or `moonshine` with fewer
than 50M parameters are accepted. Remote code and remote model downloads are
disabled. `ASR_DEVICE` defaults to `cpu`; `cuda` is an explicit deployment choice.
English-only Whisper generation omits multilingual task forcing.

## Validation

`uv run --locked pytest api -q` runs injected-engine request tests. These
verify API behavior, source-independent media limits, static isolation and
generation options; they do not establish real checkpoint accuracy or hardware
performance. The 44.1 kHz resampling test checks the bounded FFmpeg invocation
using a subprocess stub because FFmpeg is not installed on the local Windows host.
Run a real WebM/M4A/WAV decoder smoke test in the Docker image before publication.
