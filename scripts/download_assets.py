"""Download and verify revision-pinned, resumable Hugging Face assets."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

from huggingface_hub import HfApi, hf_hub_download

SOURCES = [
    ("model", "openai/whisper-tiny", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af", "artifacts/models/whisper-tiny"),
    ("model", "openai/whisper-tiny.en", "87c7102498dcde7456f24cfd30239ca606ed9063", "artifacts/models/whisper-tiny.en"),
    ("model", "moonshine-ai/moonshine-tiny", "390624ed33d594443aa4aa221f5b9f283b545b5a", "artifacts/models/moonshine-tiny"),
    ("model", "nvidia/stt_en_citrinet_256_ls", "c7cdacff0262bbb2a17771d20ec9f9f3b5cff6ed", "artifacts/models/citrinet-256"),
    ("model", "knoveleng/polyglot-lion-0.6b-v1.5", "f7a269860ddc7bc6d8c3364da87024bf99394601", "artifacts/models/polyglot-lion"),
    ("dataset", "MERaLiON/Multitask-National-Speech-Corpus-v1", "d169debbce4a2dc07f7293360d3eed33c06793b9", "data/raw/meralion"),
    ("dataset", "mjwong/SASRBench-v1", "175811c37cfb2d1893f304d62b9c0249bbb4b2f6", ".arena-private/raw/sasrbench"),
]


def save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def get_lock() -> dict:
    path = ROOT / "config/assets.lock.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    api = HfApi()
    repositories = []
    for kind, repo, revision, destination in SOURCES:
        info = api.repo_info(repo_id=repo, repo_type=kind, revision=revision, files_metadata=True)
        if info.sha != revision:
            raise RuntimeError(f"Revision mismatch: {repo}")
        files = []
        for sibling in info.siblings:
            if repo.startswith("MERaLiON/") and sibling.rfilename not in {"README.md", ".gitattributes"} and not sibling.rfilename.startswith("ASR-PART3-Train/"):
                continue
            lfs = sibling.lfs
            files.append({"path": sibling.rfilename, "bytes": sibling.size,
                          "sha256": lfs.sha256 if lfs else None,
                          "git_blob_sha1": sibling.blob_id if not lfs else None})
        repositories.append({"repo_type": kind, "repo_id": repo, "revision": revision,
                             "destination": destination, "files": files})
    result = {"schema_version": 1, "repositories": repositories}
    save_json(path, result)
    return result


def verify(path: Path, entry: dict) -> str:
    if path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Size mismatch: {path}")
    if entry["sha256"]:
        digest = hashlib.sha256()
    else:
        digest = hashlib.sha1()
        digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    expected = entry["sha256"] or entry["git_blob_sha1"]
    if digest.hexdigest() != expected:
        raise ValueError(f"Content digest mismatch: {path}")
    return digest.hexdigest()


def download_one(repository: dict, entry: dict) -> dict:
    label = f"{repository['repo_id']}/{entry['path']}"
    for attempt in range(4):
        try:
            path = Path(hf_hub_download(
                repo_id=repository["repo_id"], repo_type=repository["repo_type"],
                revision=repository["revision"], filename=entry["path"],
                local_dir=ROOT / repository["destination"],
            ))
            digest = verify(path, entry)
            print(f"VERIFIED {label} ({entry['bytes']:,} bytes)", flush=True)
            return {"repo_id": repository["repo_id"], "revision": repository["revision"],
                    "file": entry["path"], "local_path": path.relative_to(ROOT).as_posix(),
                    "bytes": entry["bytes"], "digest": digest}
        except Exception as error:
            print(f"RETRY {attempt + 1}/4 {label}: {error}", flush=True)
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["all", "models", "data"], default="all")
    parser.add_argument("--train-shards", type=int, default=1,
                        help="Deterministically spread source shards across the corpus.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.train_shards < 1 or args.train_shards > 171:
        parser.error("--train-shards must be in [1, 171]")
    tasks = []
    for repo in get_lock()["repositories"]:
        if args.group == "models" and repo["repo_type"] != "model":
            continue
        if args.group == "data" and repo["repo_type"] != "dataset":
            continue
        files = repo["files"]
        if repo["repo_id"].startswith("MERaLiON/"):
            shards = sorted(f["path"] for f in files if f["path"].startswith("ASR-PART3-Train/"))
            # A fixed pseudo-random order permits extending the sample without replacing shards.
            shards.sort(key=lambda path: hashlib.sha256(f"20261219:{path}".encode()).digest())
            selected = set(shards[:args.train_shards]) | {"README.md", ".gitattributes"}
            files = [f for f in files if f["path"] in selected]
        tasks.extend((repo, entry) for entry in files)
    print(f"Downloading/verifying {len(tasks)} files, {sum(f['bytes'] for _, f in tasks):,} bytes", flush=True)
    manifest_path = ROOT / f"artifacts/download-{args.group}.json"
    completed, failures = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, *task): task for task in tasks}
        for future in concurrent.futures.as_completed(futures):
            try:
                completed.append(future.result())
            except Exception as error:
                repo, entry = futures[future]
                failures.append({"repo_id": repo["repo_id"], "file": entry["path"], "error": str(error)})
            save_json(manifest_path, {"verified": completed, "failed": failures,
                                     "complete": len(completed) == len(tasks) and not failures})
    if failures:
        raise SystemExit(f"{len(failures)} downloads failed; see {manifest_path}")
    print(f"COMPLETE: {len(completed)} verified files; manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
