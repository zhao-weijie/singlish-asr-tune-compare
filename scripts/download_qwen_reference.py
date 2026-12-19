"""Acquire the frozen, native-Transformers Qwen ASR reference, with content verification."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
from pathlib import Path

from download_assets import ROOT, download_one, save_json
from huggingface_hub import HfApi
from safetensors import safe_open

REPO_ID = "Qwen/Qwen3-ASR-0.6B-hf"
REVISION = "7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c"
DESTINATION = "artifacts/models/qwen3-asr-0.6b-hf"
LOCK_PATH = ROOT / "config/qwen-reference.lock.json"
REPORT_PATH = ROOT / "artifacts/qwen-reference-download.json"


def get_lock() -> dict:
    if LOCK_PATH.exists():
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        if lock["repo_id"] != REPO_ID or lock["revision"] != REVISION:
            raise ValueError("Existing Qwen lock does not match the pinned reference")
        return lock
    info = HfApi().model_info(REPO_ID, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise ValueError("Upstream did not resolve the pinned revision")
    files = []
    for sibling in info.siblings:
        # Download one complete inference representation, not redundant framework weights.
        if sibling.rfilename.endswith((".bin", ".msgpack", ".h5", ".pt", ".ckpt", ".onnx")):
            continue
        lfs = sibling.lfs
        files.append({"path": sibling.rfilename, "bytes": sibling.size,
                      "sha256": lfs.sha256 if lfs else None,
                      "git_blob_sha1": sibling.blob_id if not lfs else None})
    if not any(entry["path"] == "model.safetensors" for entry in files):
        raise ValueError("Expected a complete single-file safetensors checkpoint")
    lock = {
        "schema_version": 1,
        "repo_type": "model", "repo_id": REPO_ID, "revision": REVISION,
        "destination": DESTINATION,
        "role": "frozen_inference_reference",
        "expected_bytes": sum(entry["bytes"] for entry in files),
        "files": files,
        "runtime": {
            "transformers": ">=5.13.0",
            "model_class": "AutoModelForMultimodalLM / Qwen3ASRForConditionalGeneration",
            "processor_class": "AutoProcessor",
            "remote_code_required": False,
            "source": f"https://huggingface.co/{REPO_ID}/blob/{REVISION}/README.md",
            "note": "Acquisition only. GPU/PyTorch runtime must be provided separately; no inference has been run.",
        },
    }
    # Persist expected sizes, digests and revision before starting the bulky transfer.
    save_json(LOCK_PATH, lock)
    return lock


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    lock = get_lock()
    report = {
        "repo_id": REPO_ID, "revision": REVISION, "role": lock["role"],
        "destination": DESTINATION,
        "expected_bytes": lock["expected_bytes"], "expected_files": len(lock["files"]),
        "complete": False, "status": "downloading", "verified": [], "failed": [],
        "runtime": lock["runtime"],
    }
    save_json(REPORT_PATH, report)
    print(f"QWEN REFERENCE: {len(lock['files'])} files, {lock['expected_bytes']:,} bytes, revision {REVISION}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, lock, entry): entry for entry in lock["files"]}
        for future in concurrent.futures.as_completed(futures):
            try:
                report["verified"].append(future.result())
            except Exception as error:
                report["failed"].append({"file": futures[future]["path"], "error": str(error)})
            save_json(REPORT_PATH, report)
    if report["failed"]:
        report["status"] = "failed"
        save_json(REPORT_PATH, report)
        raise SystemExit(f"Qwen reference download failed; see {REPORT_PATH}")
    model_directory = ROOT / DESTINATION
    with safe_open(str(model_directory / "model.safetensors"), framework="numpy") as checkpoint:
        parameter_count = sum(math.prod(checkpoint.get_slice(key).get_shape()) for key in checkpoint.keys())
        tensor_count = len(checkpoint.keys())
    for configuration in model_directory.glob("*.json"):
        json.loads(configuration.read_text(encoding="utf-8"))
    config = json.loads((model_directory / "config.json").read_text(encoding="utf-8"))
    report.update({"complete": True, "status": "verified", "download_bytes": sum(entry["bytes"] for entry in report["verified"]),
        "checkpoint_validation": {"format": "safetensors", "stored_parameters": parameter_count,
            "tensors": tensor_count, "architectures": config.get("architectures"),
            "model_type": config.get("model_type"), "all_json_parsed": True,
            "content_digests_verified": True, "inference_run": False}})
    save_json(REPORT_PATH, report)
    print(json.dumps({key: value for key, value in report.items() if key not in {"verified", "runtime"}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
