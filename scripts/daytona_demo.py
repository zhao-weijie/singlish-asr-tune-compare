"""Stage the pinned demo and launch it on one Daytona CPU sandbox.

Build the frontend first. Prepare is local and credential-free. Both commands
default to the baseline. An explicitly approved --candidate release JSON enables
comparison. Launch requires DAYTONA_API_KEY in the environment and exposes port
7860 after readiness checks; rerun with --sandbox ID to recover a prior launch.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts/demo-baseline.tar"
COMPARISON_BUNDLE = ROOT / "artifacts/demo-comparison.tar"
BASE_MODEL = "openai/whisper-tiny"
REVISION = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
BASE_WEIGHTS_SHA256 = "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395"
MODEL_ID = f"whisper-tiny-base-{REVISION}"
LABEL = "Whisper-tiny (base model)"
SANDBOX_NAME = "singlish-asr-demo"
APP = "/tmp/singlish-asr-demo"
PORT = 7860
CANDIDATE_DIR = "artifacts/models/whisper-tiny-candidate"
CANDIDATE_REQUIRED = {"model.safetensors", "config.json", "generation_config.json", "tokenizer_config.json"}
CANDIDATE_FILES = CANDIDATE_REQUIRED | {"processor_config.json", "preprocessor_config.json", "tokenizer.json",
                                       "merges.txt", "vocab.json", "added_tokens.json", "normalizer.json",
                                       "special_tokens_map.json"}
METADATA_FILES = {"config.json", "generation_config.json", "tokenizer_config.json",
                  "processor_config.json", "preprocessor_config.json"}
LIFECYCLE = {"timeout_seconds": 7200, "on_timeout": "delete",
             "idle_expiry_seconds": 5400, "on_idle_timeout": "delete"}
WEB_SUFFIXES = {".js", ".css", ".svg", ".png", ".jpg", ".jpeg", ".webp",
                ".avif", ".ico", ".woff", ".woff2", ".ttf"}


def web_files() -> list[Path]:
    index = ROOT / "web/dist/index.html"
    if not index.is_file():
        raise ValueError("Run npm run build first")
    assets = sorted(path for path in (index.parent / "assets").rglob("*") if path.is_file())
    for path in assets:
        if path.suffix.lower() not in WEB_SUFFIXES:
            raise ValueError(f"Unexpected public build asset: {path.name}")
    files = [index, *assets]
    if any(path.is_symlink() or not path.resolve().is_relative_to(index.parent.resolve()) for path in files):
        raise ValueError("Built web files must be regular files under web/dist")
    return files


def baseline_files() -> list[Path]:
    manifest = json.loads((ROOT / "config/model-staging-manifest.json").read_text(encoding="utf-8"))
    entry = next(model for model in manifest["models"] if model["repo_id"] == BASE_MODEL)
    lock = json.loads((ROOT / "config/assets.lock.json").read_text(encoding="utf-8"))
    source = next(model for model in lock["repositories"] if model["repo_id"] == BASE_MODEL)
    if (entry["revision"] != REVISION or source["revision"] != REVISION
            or source["destination"] != entry["directory"]):
        raise ValueError("Baseline and asset locks disagree with the pinned revision")
    records = {record["path"]: record for record in source["files"]}
    directory = ROOT / entry["directory"]
    files = []
    for name in entry["files"]:
        path = directory / name
        record = records[name]
        if path.is_symlink() or path.stat().st_size != record["bytes"]:
            raise ValueError(f"Unexpected baseline file: {name}")
        if record["sha256"]:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            expected = record["sha256"]
        else:
            data = path.read_bytes()
            digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            expected = record["git_blob_sha1"]
        if digest != expected:
            raise ValueError(f"Baseline hash mismatch: {name}")
        files.append(path)
    return files


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def candidate_release(path: Path) -> tuple[dict, list[Path]]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("status") != "ready" or config.get("release_scope") != "experimental-comparison":
        raise ValueError("Candidate must have explicit ready experimental-comparison release approval")
    model_id = config.get("model_id")
    label = config.get("label")
    revision = config.get("model_revision")
    if (not isinstance(model_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,150}", model_id)
            or model_id == MODEL_ID or not isinstance(label, str) or not label.strip()
            or len(label) > 150 or label == LABEL):
        raise ValueError("Candidate requires its own ID and label")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", revision):
        raise ValueError("Candidate model_revision must be the SHA-256 of model.safetensors")
    revision = revision.lower()
    if revision == BASE_WEIGHTS_SHA256:
        raise ValueError("Candidate weights are identical to the baseline")
    checkpoint = (ROOT / config["checkpoint_path"]).resolve()
    files = [checkpoint / name for name in sorted(CANDIDATE_FILES) if (checkpoint / name).exists()]
    names = {file.name for file in files}
    if (not CANDIDATE_REQUIRED <= names or not names & {"processor_config.json", "preprocessor_config.json"}
            or not ("tokenizer.json" in names or {"merges.txt", "vocab.json"} <= names)):
        raise ValueError("Candidate checkpoint lacks complete weights and processor files")
    if any(file.is_symlink() or not file.is_file() or not file.stat().st_size for file in files):
        raise ValueError("Candidate checkpoint must contain regular, nonempty model files")
    model_configuration = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if model_configuration.get("model_type") != "whisper":
        raise ValueError("Candidate must be a local Whisper checkpoint")
    if file_hash(checkpoint / "model.safetensors") != revision:
        raise ValueError("Candidate weights do not match the approved model_revision")
    public_config = {"status": "ready", "release_scope": "experimental-comparison", "model_id": model_id,
                     "label": label, "model_revision": revision, "checkpoint_path": CANDIDATE_DIR}
    return public_config, files


def portable_metadata(path: Path) -> dict:
    metadata = json.loads(path.read_text(encoding="utf-8"))

    def clean(values: dict) -> None:
        for key in ("_name_or_path", "name_or_path"):
            values.pop(key, None)
        for key in ("tokenizer_file", "vocab_file", "merges_file"):
            value = values.get(key)
            if isinstance(value, str) and ("/" in value or "\\" in value):
                filename = value.replace("\\", "/").rsplit("/", 1)[-1]
                if filename not in CANDIDATE_FILES:
                    raise ValueError(f"Unexpected path in candidate metadata: {key}")
                values[key] = filename
        for value in values.values():
            if isinstance(value, dict):
                clean(value)

    clean(metadata)
    return metadata


def archive_json(archive: tarfile.TarFile, name: str, config: dict) -> None:
    data = (json.dumps(config, ensure_ascii=False, indent=2) + "\n").encode()
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


def prepare(bundle: Path, candidate_path: Path | None = None) -> dict | None:
    files = [ROOT / path for path in ("api/__init__.py", "api/main.py", "api/compare.py", "pyproject.toml",
                                      "uv.lock", ".python-version")]
    files.extend(web_files())
    files.extend(baseline_files())
    config = json.loads((ROOT / "config/champion.example.json").read_text(encoding="utf-8"))
    config.update(status="ready", model_id=MODEL_ID, label=LABEL,
                  checkpoint_path="artifacts/models/whisper-tiny", model_revision=REVISION,
                  notes="Unmodified multilingual Whisper-tiny baseline from openai/whisper-tiny.")
    candidate, candidate_files = candidate_release(candidate_path) if candidate_path else (None, [])
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=bundle.parent, delete=False) as temp:
        staged = Path(temp.name)
    try:
        with tarfile.open(staged, "w") as archive:
            for path in files:
                archive.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
            for name in ("config/champion.json", "config/baseline.rollback.json"):
                archive_json(archive, name, config)
            if candidate:
                for path in candidate_files:
                    name = f"{CANDIDATE_DIR}/{path.name}"
                    if path.name in METADATA_FILES:
                        archive_json(archive, name, portable_metadata(path))
                    else:
                        archive.add(path, arcname=name, recursive=False)
                archive_json(archive, "config/candidate.json", candidate)
        with tarfile.open(staged, "r") as archive:
            if candidate:
                weights = archive.extractfile(f"{CANDIDATE_DIR}/model.safetensors")
                if weights is None or hashlib.file_digest(weights, "sha256").hexdigest() != candidate["model_revision"]:
                    raise ValueError("Candidate changed while preparing the bundle")
            count = len(archive.getmembers())
        staged.replace(bundle)
    finally:
        staged.unlink(missing_ok=True)
    print(f"Bundle prepared: {bundle} ({bundle.stat().st_size:,} bytes; {count} files)", flush=True)
    return candidate


def remote_result(sandbox, command: str, *, cwd: str | None = None, timeout: int = 60) -> str:
    result = sandbox.exec(command, cwd=cwd, timeout=timeout)
    if result.exit_code != 0:
        raise RuntimeError(f"Sandbox command failed ({result.exit_code}): {result.output}")
    return result.stdout


def validate_release(health: dict, model: dict, comparison: dict, candidate: dict | None) -> None:
    baseline = {"id": MODEL_ID, "label": LABEL}
    expected_candidate = {"id": candidate["model_id"], "label": candidate["label"]} if candidate else None
    if health.get("model_ready") is not True:
        raise RuntimeError("ASR booted but the baseline checkpoint did not initialize")
    if model.get("id") != MODEL_ID or model.get("label") != LABEL:
        raise RuntimeError(f"Unexpected baseline model: {model}")
    if (comparison.get("ready") is not bool(candidate) or comparison.get("baseline") != baseline
            or comparison.get("candidate") != expected_candidate):
        raise RuntimeError(f"Unexpected comparison availability or model IDs: {comparison}")


def wait_ready(sandbox, candidate: dict | None) -> None:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        result = sandbox.exec(f"curl -fsS --max-time 5 http://127.0.0.1:{PORT}/api/health", timeout=10)
        if result.exit_code == 0:
            model = json.loads(remote_result(sandbox, f"curl -fsS http://127.0.0.1:{PORT}/api/model"))
            comparison = json.loads(remote_result(sandbox, f"curl -fsS http://127.0.0.1:{PORT}/api/comparison"))
            validate_release(json.loads(result.stdout), model, comparison, candidate)
            return
        time.sleep(3)
    raise RuntimeError("ASR server did not become ready in three minutes")


def check_public(url: str, candidate: dict | None) -> None:
    headers = {"X-Daytona-Skip-Preview-Warning": "true"}
    with urlopen(Request(f"{url}/api/health", headers=headers), timeout=30) as response:
        health = json.load(response)
    with urlopen(Request(f"{url}/api/model", headers=headers), timeout=30) as response:
        model = json.load(response)
    with urlopen(Request(f"{url}/api/comparison", headers=headers), timeout=30) as response:
        comparison = json.load(response)
    validate_release(health, model, comparison, candidate)
    with urlopen(Request(url, headers=headers), timeout=30) as response:
        if response.headers.get_content_type() != "text/html":
            raise RuntimeError("Public frontend did not serve HTML")


def sandbox_resources():
    from daytona.v2 import Resources

    return Resources(cpu=2, cpu_max=2, memory_mib=4096, memory_max_mib=4096,
                     disk_mib=10240, disk_max_mib=10240)


def launch(bundle: Path, candidate_path: Path | None = None, sandbox_id: str | None = None) -> None:
    from daytona import Daytona

    if not os.environ.get("DAYTONA_API_KEY"):
        raise SystemExit("Set DAYTONA_API_KEY in the local controller environment first")
    candidate = prepare(bundle, candidate_path)
    digest = file_hash(bundle)
    release_dir = f"{APP}/{digest[:24]}"
    with Daytona() as client:
        daytona = client.v2
        daytona.list(limit=1)  # Confirm access before provisioning a sandbox.
        if sandbox_id:
            sandbox = daytona.get(sandbox_id)
            if not sandbox.labels or sandbox.labels.get("app") != SANDBOX_NAME:
                raise RuntimeError("Recovery sandbox is not labeled as the Singlish ASR demo")
        else:
            sandbox = daytona.create(name=SANDBOX_NAME, labels={"app": SANDBOX_NAME},
                                     resources=sandbox_resources(), lifecycle_policy=LIFECYCLE,
                                     persistent=False, wait_seconds=120)
        print(f"Sandbox: {sandbox.id}; state: {sandbox.state}", flush=True)
        if sandbox.ports.is_in_use(PORT):
            # A prior launch may have started the correct server but lost the
            # controller connection during preview setup. Revalidate it in place.
            wait_ready(sandbox, candidate)
        else:
            remote_result(sandbox, f"mkdir -p {release_dir}")
            sandbox.fs.upload_file(bundle, f"{release_dir}/bundle.tar", atomic=True)
            remote_result(sandbox, f"echo '{digest}  bundle.tar' | sha256sum -c - && tar -xf bundle.tar && rm bundle.tar",
                          cwd=release_dir)
            setup = """
set -eu
if ! command -v ffmpeg >/dev/null; then
    if [ "$(id -u)" -eq 0 ]; then
        apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1
    else
        sudo apt-get update && sudo apt-get install -y --no-install-recommends ffmpeg libsndfile1
    fi
fi
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/0.9.26/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv sync --locked --no-default-groups --extra inference
"""
            print("Installing FFmpeg and the locked CPU inference environment", flush=True)
            remote_result(sandbox, setup, cwd=release_dir, timeout=900)
            handle = sandbox.process.start(
                'export PATH="$HOME/.local/bin:$PATH"; exec uv run --locked --no-default-groups --extra inference '
                'uvicorn api.compare:app --host 0.0.0.0 --port 7860 --no-access-log',
                cwd=release_dir, name=SANDBOX_NAME, keep_logs="none",
                env={"ASR_DEVICE": "cpu", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                     "ASR_THREADS_PER_MODEL": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                     "CHAMPION_CONFIG": f"{release_dir}/config/champion.json",
                     "CANDIDATE_CONFIG": f"{release_dir}/config/candidate.json",
                     "PYTHONUNBUFFERED": "1"},
            )
            print(f"Server process: {handle.id}", flush=True)
            try:
                wait_ready(sandbox, candidate)
            except Exception:
                # Only stop the process this call started; leave the sandbox
                # available for retrying an approved bundle or the baseline.
                try:
                    handle.kill(escalate_after=5)
                except Exception as cleanup_error:
                    print(f"Process {handle.id} needs recovery: {cleanup_error}", flush=True)
                raise
        endpoint = sandbox.ports.expose(PORT, public=True)
        url = endpoint.url.rstrip("/")
        if not url.startswith("https://"):
            raise RuntimeError("Daytona did not provide an HTTPS preview URL")
        # Daytona's preview routing can take a short time to propagate.
        for attempt in range(10):
            try:
                check_public(url, candidate)
                break
            except (URLError, TimeoutError) as error:
                if attempt == 9:
                    raise RuntimeError(f"Public preview checks failed for {url}") from error
                time.sleep(3)
        print(f"Public demo: {url}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "launch"))
    parser.add_argument("--bundle", type=Path, help="Override the local archive path")
    parser.add_argument("--candidate", type=Path, help="Explicitly approved experimental candidate release JSON")
    parser.add_argument("--sandbox", help="Recover an earlier launch in the named demo sandbox by ID")
    args = parser.parse_args()
    bundle = args.bundle or (COMPARISON_BUNDLE if args.candidate else BUNDLE)
    if args.command == "prepare":
        prepare(bundle, args.candidate)
    else:
        launch(bundle, args.candidate, args.sandbox)


if __name__ == "__main__":
    main()
