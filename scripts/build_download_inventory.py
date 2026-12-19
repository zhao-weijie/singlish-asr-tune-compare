"""Build the download inventory and compact model staging manifest from locks/reports."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from download_assets import ROOT, save_json


def read(relative: str, default=None):
    path = ROOT / relative
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def main() -> None:
    original = read("config/assets.lock.json")["repositories"]
    verified = read("artifacts/download-all.json", {}).get("verified", [])
    verified_keys = {(r["repo_id"], r["file"]) for r in verified}
    entries, staging = [], []
    for repo in original:
        cached = [f for f in repo["files"] if (ROOT / repo["destination"] / f["path"]).is_file()]
        complete = all((repo["repo_id"], f["path"]) in verified_keys for f in cached)
        if repo["repo_type"] == "model":
            has_safe = any(f["path"].endswith(".safetensors") for f in cached)
            selected = [f for f in cached if not (
                f["path"].endswith((".msgpack", ".h5"))
                or f["path"] == "training_args.bin"
                or (has_safe and f["path"] == "pytorch_model.bin")
            )]
            staging.append({"repo_id": repo["repo_id"], "revision": repo["revision"],
                "directory": repo["destination"], "files": [f["path"] for f in selected],
                "bytes": sum(f["bytes"] for f in selected)})
            purpose = "optional NeMo challenger" if "citrinet" in repo["repo_id"] else (
                "frozen Singapore adaptation reference" if "polyglot" in repo["repo_id"] else "priority training candidate")
            note = "Stage only one complete weight format; duplicate formats remain cached locally."
        else:
            purpose = "training source; three sampled shards" if repo["repo_id"].startswith("MERaLiON/") else "benchmark source and curated English-dominant controls"
            note = "Audio already downloaded; use transcript projection for additional curation."
        entries.append({"asset": repo["repo_id"], "purpose": purpose,
            "status": "verified_cached" if complete and cached else "incomplete",
            "download_bytes": sum(f["bytes"] for f in cached),
            "new_bytes_required": 0, "location": repo["destination"], "note": note})

    qwen_lock = read("config/qwen-reference.lock.json")
    qwen_report = read("artifacts/qwen-reference-download.json", {})
    if qwen_lock:
        entries.append({"asset": qwen_lock["repo_id"], "purpose": "frozen unadapted reference for Polyglot comparison",
            "status": "verified_cached" if qwen_report.get("complete") else "downloading",
            "download_bytes": qwen_lock["expected_bytes"],
            "new_bytes_required": 0 if qwen_report.get("complete") else qwen_lock["expected_bytes"],
            "location": qwen_lock["destination"], "note": "Outside 50M limit; inference only. Native Transformers >=5.13."})
        staging.append({"repo_id": qwen_lock["repo_id"], "revision": qwen_lock["revision"],
            "directory": qwen_lock["destination"], "files": [f["path"] for f in qwen_lock["files"]],
            "bytes": qwen_lock["expected_bytes"]})

    runtime_report = read("artifacts/runtime-download-report.json", {})
    entries.append({"asset": "Linux CPython 3.11 CUDA training/inference wheelhouse",
        "purpose": "shared Whisper/Moonshine/PEFT/Qwen runtime; one download for repeated workers",
        "status": "verified_cached" if runtime_report.get("complete") else "resolving_or_downloading",
        "download_bytes": runtime_report.get("bytes_planned", runtime_report.get("total_bytes", runtime_report.get("expected_bytes"))),
        "new_bytes_required": 0 if runtime_report.get("complete") else None,
        "location": "artifacts/runtime", "report": "artifacts/runtime-download-report.json",
        "note": "Linux binaries are cached on Windows, not installed here. Host driver/GPU compatibility still needs a pilot."})

    curated_report = read("artifacts/curated-eval-audio-download.json", {})
    entries.append({"asset": "Curated evaluation audio (new Part4 clips)",
        "purpose": "1,000 total development/blind clips, with mixed-language cases selected from text first",
        "status": "verified_cached" if curated_report.get("complete") else curated_report.get("status", "awaiting_text_selection"),
        "download_bytes": curated_report.get("expected_missing_audio_bytes"),
        "new_bytes_required": 0 if curated_report.get("complete") else (
            max(0, curated_report["expected_missing_audio_bytes"] - curated_report.get("audio_transfer_bytes", 0))
            if "expected_missing_audio_bytes" in curated_report else None),
        "verified_clips": curated_report.get("verified_clips", 0),
        "location": ".arena-private/evaluation-audio", "report": "artifacts/curated-eval-audio-download.json",
        "note": "500 development +500 blind total; 500 cached SASR clips reused, 500 selected Part4 clips fetched individually (426.4 MB), saving 413.7 MB versus full Part4 shards. Match pinned transcript/revision before transfer."})

    sources = read("config/evaluation-source-candidates.lock.json", {}).get("subsets", [])
    for subset in sources:
        entries.append({"asset": f"MERaLiON/{subset['subset']} full audio shards", "purpose": "reserve evaluation source",
            "status": "not_queued", "download_bytes": subset["full_audio_bytes"], "new_bytes_required": 0,
            "location": None, "note": "Text projected by HTTP range reads. Full audio shards unnecessary for curated evaluation."})

    extra_training = read("config/training-source-candidates.lock.json")
    if extra_training:
        entries.append({"asset": "MERaLiON/ASR-PART4-Train", "purpose": "conditional code-switching training extension",
            "status": "metadata_pinned_audio_not_queued", "download_bytes": extra_training["full_audio_bytes"],
            "new_bytes_required": 0, "location": None,
            "note": "Full source is 17 shards /8.08 GB. Current Part3 training pool has sparse script mixing; if the curated benchmark calls for more switching supervision, project Part4 training texts first and fetch only a targeted sample. No bulk training extension started."})

    for asset, purpose, note in [
        ("Remaining ASR-PART3-Train audio", "larger training pool", "83.6 GB corpus; current 7.5-hour candidate sample is enough for initial 25-minute experiments. Curate transcripts before extending."),
        ("NeMo training runtime", "optional Citrinet environment", "Checkpoint is cached. Defer the separate large NeMo/CUDA dependency stack until priority candidates are measured."),
        ("Legacy Polyglot-Lion qwen-asr runtime", "existing adapted reference", "qwen-asr==0.0.6 pins Transformers 4.57.6 and Accelerate 1.12.0; it needs an isolated legacy environment. The modern native-Qwen wheelhouse does not cover this wrapper; reuse CUDA wheels if resolving it later."),
        ("Noise / room impulse response corpora", "optional augmentation", "Initial speed/gain/noise augmentations need no external corpus. Add real noise data only for a specific measured error mode."),
        ("Larger Qwen / Whisper teachers", "optional accuracy references", "Existing Polyglot and Qwen 0.6B references suffice; larger checkpoints do not meet the training parameter cap."),
        ("CUDA development toolkit and local Docker GPU images", "optional compilation / local execution", "Binary wheels include runtime libraries. The local machine has no detected Docker or nvidia-smi command. Choose/pin a cloud image after worker GPU/driver is known."),
    ]:
        entries.append({"asset": asset, "purpose": purpose, "status": "deferred",
                        "download_bytes": None, "new_bytes_required": 0, "location": None, "note": note})

    redundant = sum(e["download_bytes"] for e in entries[:len(original)] if e["asset"] in {r["repo_id"] for r in original if r["repo_type"] == "model"})
    original_staging_bytes = sum(x["bytes"] for x in staging if not x["repo_id"].startswith("Qwen/"))
    result = {"generated_at": datetime.now(timezone.utc).isoformat(), "entries": entries,
        "original_download_bytes_verified": sum(r["bytes"] for r in verified),
        "model_staging_bytes": sum(x["bytes"] for x in staging),
        "redundant_model_bytes_not_staged": redundant - original_staging_bytes,
        "transport_policy": ["Curate text before fetching new audio.",
            "Stage one canonical checkpoint format, not all framework variants.",
            "Reuse one immutable wheelhouse/base image across workers.",
            "Local caches are complete only locally; no Daytona/Nosana remote cache has been populated in this task.",
            "Keep blind data/controller manifests out of training worker inputs."],
        "worker_reports": ["artifacts/transcript-curation-report.json", "artifacts/qwen-reference-download.json",
                           "artifacts/runtime-download-report.json", "artifacts/curated-eval-audio-download.json"]}
    save_json(ROOT / "artifacts/download-inventory.json", result)
    save_json(ROOT / "config/model-staging-manifest.json", {"models": staging,
        "note": "Model assets only; training/evaluation data are staged separately by controller."})
    lines = ["# Download inventory", "", f"Updated: {result['generated_at']}", "",
        "Sizes use decimal GB. Models/wheels are checked against upstream digests. Curated audio is matched to pinned source revision/text, decoded and given local checksums; exact validation scope is in each report. Runtime execution is a separate check.", "",
        "| Asset | Size | State | Purpose |", "| --- | ---: | --- | --- |"]
    for entry in entries:
        size = f"{entry['download_bytes'] / 1e9:.3f} GB" if entry["download_bytes"] is not None else "not resolved / not needed"
        lines.append(f"| {entry['asset']} | {size} | {entry['status']} | {entry['purpose']} |")
    lines.extend(["", "## Transfer policy", ""])
    lines.extend(f"- {rule}" for rule in result["transport_policy"])
    lines.extend(["", f"The model staging manifest avoids {result['redundant_model_bytes_not_staged'] / 1e9:.3f} GB of duplicate TensorFlow/Flax/PyTorch formats and training-only files.", "",
        "`config/model-staging-manifest.json` contains exact paths and revisions for worker inputs.", "",
        "## Asset decisions", ""])
    lines.extend(f"- **{entry['asset']}**: {entry['note']}" for entry in entries)
    (ROOT / "artifacts/download-inventory.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Inventory: {len(entries)} entries; compact model staging: {result['model_staging_bytes'] / 1e9:.3f} GB")


if __name__ == "__main__":
    main()
