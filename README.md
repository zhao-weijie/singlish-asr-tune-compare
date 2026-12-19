# Singlish ASR arena

React/TypeScript recording and upload demo, FastAPI inference, and reproducible
ASR acquisition, curation, training and private evaluation tooling. Illustrative
text is labeled and never substituted for model output. A checkpoint being
available does not establish accuracy or qualify it for promotion.

## Local demo

Requires Node 22.12+, Python 3.11 and uv. From the repository root:

```powershell
npm ci
uv sync --locked
npm run dev
```

In another terminal, start the API:

```powershell
uv run --locked uvicorn api.compare:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open <http://127.0.0.1:5173>. Recording and illustrative previews work without
models. The comparison service supports a baseline alone or a baseline and
experimental candidate. `api.main:app` provides the single-model API.

Copy `config/champion.example.json` to ignored `config/champion.json`, set a
local checkpoint path, immutable revision, truthful label and `status: ready`.
Install and run with the `inference` extra for CPU inference:

```powershell
uv sync --locked --extra inference
uv run --locked --extra inference uvicorn api.compare:app --host 127.0.0.1 --port 8000 --no-access-log
```

`CHAMPION_CONFIG` and `CANDIDATE_CONFIG` override the baseline and candidate
manifest paths. Missing or unloadable checkpoints remain explicitly unavailable.
See [API documentation](api/README.md) for limits and model requirements.
FFmpeg is needed for browser recordings, MP3 and resampling; native 16 kHz mono
WAV decoding works without it. Uploads are limited to 30 seconds and 5 MiB.

## Deployment

```powershell
npm run build
uv run --locked scripts/daytona_demo.py prepare
```

Preparation verifies the pinned Whisper-tiny baseline against committed asset
locks and builds an allowlisted archive under ignored `artifacts/`. Download
assets first as described below. `launch` provisions a Daytona CPU sandbox and
exposes the service after readiness checks; it requires `DAYTONA_API_KEY` in the
controller environment. Installing the SDK does not provision a sandbox.

An explicitly approved experimental checkpoint can be staged with
`--candidate path/to/release.json`. The release must declare
`release_scope: experimental-comparison`, a distinct ID and label, and the weights' SHA-256 as
`model_revision`. This is release configuration, not evidence of benchmark gains.

The Docker image serves the single-model API and built frontend on port 7860:

```powershell
docker build -t singlish-demo .
```

Mount the promoted checkpoint read-only and its manifest at
`/app/config/champion.json`, with a matching container checkpoint path. The image
boots without a model in an unavailable state. Keep private data and experiment
artifacts out of public deployments.

## Research tooling

`config/assets.lock.json` pins model/data revisions and upstream file digests.
Additional source candidates, the Qwen reference, canonical model staging files
and a separate Linux CUDA wheelhouse have their own locks under `config/`.

```powershell
.\scripts\setup-assets.ps1
```

This installs locked dependencies, downloads/verifies assets and prepares a
candidate training sample. The scripts under `scripts/` also support
transcript-first evaluation curation, frozen audio acquisition, bounded
Whisper-tiny training and paired private evaluation. Use each script's `--help`
for its inputs. Training requires a compatible inference/training runtime;
keep Linux CUDA wheels separate from the CPU development extra.

Raw data, `.arena-private`, caches, reports and benchmark audio stay local and
are gitignored. Copy only approved inputs into experiment environments. Blind
evaluation belongs to a separate controller. Text and PCM overlap checks do not
establish speaker or recording separation; that provenance remains unverified.
Publish only explicitly promoted checkpoints and separately authorized examples.

## Checks and dependencies

```powershell
npm run build
npm run test:web
uv run --locked pytest api scripts -q
```

Browser tests use installed Chrome locally and Chromium in CI. API tests use
injected engines; passing tests do not certify actual model accuracy or latency.

`pyproject.toml` and `uv.lock` are authoritative. Change Python dependencies with
`uv add` / `uv remove`. Regenerate compatibility exports rather than editing them:

```powershell
uv export --locked --no-default-groups --no-hashes --no-emit-project -o requirements-api.lock.txt
uv export --locked --only-group assets --no-hashes --no-emit-project -o requirements-assets.lock.txt
uv export --locked --only-group dev --no-hashes --no-emit-project -o requirements-dev.txt
```
