"""Controller-only acquisition of selected, transcript-pinned Part4 audio clips.

The datasets-server response must reproduce the frozen transcript exactly and
its individual audio URL must identify the pinned repository revision. Signed
URLs remain in memory and are never emitted or written to acquisition reports.
No complete audio Parquet shards are downloaded.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from download_assets import ROOT, save_json

REPO = "MERaLiON/Multitask-National-Speech-Corpus-v1"
REVISION = "d169debbce4a2dc07f7293360d3eed33c06793b9"
SUBSET = "ASR-PART4-Test"
SASR_REPO = "mjwong/SASRBench-v1"
SASR_REVISION = "175811c37cfb2d1893f304d62b9c0249bbb4b2f6"
SASR_DIRECTORY = ROOT / ".arena-private/raw/sasrbench"
PRIVATE = ROOT / ".arena-private/evaluation-audio"
REPORT_PATH = ROOT / "artifacts/curated-eval-audio-download.json"
MAX_CLIP_BYTES = 8_000_000
COUNTERS = {"metadata_response_bytes": 0, "audio_transfer_bytes": 0}
COUNTER_LOCK = threading.Lock()


class AcquisitionError(RuntimeError):
    """A safe diagnostic containing neither signed URLs nor transcripts."""


def safe_error(error: BaseException) -> str:
    if isinstance(error, AcquisitionError):
        return str(error)
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP {error.code}"
    return type(error).__name__


def increment(name: str, value: int) -> None:
    with COUNTER_LOCK:
        COUNTERS[name] += value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def source_reference(row: dict) -> str:
    for field in ["raw_source_text", "raw_reference_text", "raw_text", "source_text"]:
        if isinstance(row.get(field), str):
            return row[field]
    return row["text"]


def load_manifests(paths: list[Path]) -> tuple[list[dict], list[dict]]:
    selection, manifests = [], []
    seen = set()
    for path in paths:
        path = path.resolve()
        if not path.is_relative_to(ROOT / ".arena-private"):
            raise AcquisitionError("Input selections must be controller-private manifests")
        contents = path.read_bytes()
        digest = hashlib.sha256(contents).hexdigest()
        source_rows = [json.loads(line) for line in contents.decode("utf-8").splitlines() if line]
        manifests.append({"path": path.relative_to(ROOT).as_posix(), "sha256": digest, "rows": len(source_rows)})
        for row in source_rows:
            remote = row.get("repo_id") == REPO and row.get("revision") == REVISION and row.get("subset") == SUBSET
            local = row.get("repo_id") == SASR_REPO and row.get("revision") == SASR_REVISION and row.get("subset") == "test"
            if not (remote or local):
                raise AcquisitionError("Selection repository, config or revision is not an approved pinned evaluation source")
            text_digest = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
            if text_digest != row["text_sha256"]:
                raise AcquisitionError("Selection transcript digest does not match its text")
            raw_digest = hashlib.sha256(source_reference(row).encode("utf-8")).hexdigest()
            for field in ["raw_source_text_sha256", "raw_reference_text_sha256", "raw_text_sha256", "source_text_sha256"]:
                if field in row and row[field] != raw_digest:
                    raise AcquisitionError("Raw source-reference digest does not match its text")
            global_row = row.get("global_row_index")
            if not isinstance(global_row, int) or not 0 <= global_row < (1000 if remote else 3747):
                raise AcquisitionError("Each selected record needs an explicit in-range global_row_index")
            identity = (row["repo_id"], row["subset"], global_row)
            if identity in seen:
                raise AcquisitionError("A source row was selected more than once across input manifests")
            seen.add(identity)
            partition = row.get("curation_partition", row.get("partition", "")).removeprefix("candidate_")
            partition = {"development": "dev", "blind_test": "blind"}.get(partition, partition)
            if partition not in {"dev", "blind"}:
                raise AcquisitionError("Curated partition must identify development or blind evaluation")
            selection.append({**row, "selection_manifest": path.relative_to(ROOT).as_posix(),
                              "selection_manifest_sha256": digest, "evaluation_partition": partition,
                              "source_text_sha256": raw_digest,
                              "audio_source_kind": "part4_individual_remote" if remote else "sasrbench_cached_local"})
    if len(selection) != 1000 or any(sum(row["evaluation_partition"] == partition for row in selection) != 500 for partition in ["dev", "blind"]):
        raise AcquisitionError("Frozen selection must contain exactly 1,000 clips: 500 dev and 500 blind")
    return selection, manifests


def destination_for(selection: dict) -> Path:
    source = "part4" if selection["repo_id"] == REPO else "sasrbench"
    basename = f"{source}-{selection['global_row_index']:05d}-{selection['text_sha256'][:16]}"
    directory = PRIVATE / selection["evaluation_partition"] / "audio"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{basename}.wav"


def metadata_page(offset: int, length: int = 100) -> dict[int, dict]:
    params = urllib.parse.urlencode({"dataset": REPO, "config": SUBSET,
                                    "split": "train", "offset": offset, "length": length})
    request = urllib.request.Request("https://datasets-server.huggingface.co/rows?" + params,
        headers={"Accept-Encoding": "identity", "User-Agent": "singlish-curated-eval-acquisition/1.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read(5_000_001)
            if len(body) > 5_000_000:
                raise AcquisitionError("Metadata page unexpectedly exceeds 5 MB")
            increment("metadata_response_bytes", len(body))
            payload = json.loads(body)
            return {row["row_idx"]: row for row in payload["rows"]}
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def validated_audio_url(selection: dict, served: dict) -> str:
    if served.get("row_idx") != selection["global_row_index"]:
        raise AcquisitionError("Dataset-server row identity mismatch")
    if served.get("row", {}).get("answer") != source_reference(selection):
        raise AcquisitionError("Dataset-server transcript differs from the immutable text selection")
    if "answer" in served.get("truncated_cells", []):
        raise AcquisitionError("Dataset-server transcript was truncated")
    context = served["row"].get("context")
    if isinstance(context, list):
        context = context[0] if len(context) == 1 else None
    if not isinstance(context, dict) or not isinstance(context.get("src"), str):
        raise AcquisitionError("Dataset-server did not return an individual audio URL")
    url = context["src"]
    parsed = urllib.parse.urlparse(url)
    path = urllib.parse.unquote(parsed.path)
    expected_prefix = f"/cached-assets/{REPO}/--/{REVISION}/--/{SUBSET}/train/{selection['global_row_index']}/context/"
    if parsed.scheme != "https" or parsed.hostname != "datasets-server.huggingface.co" or not path.startswith(expected_prefix):
        raise AcquisitionError("Individual audio URL is not bound to the expected pinned repository/config/row")
    return url


def probe_audio(selection: dict, url: str) -> dict:
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, method="HEAD", headers={"Accept-Encoding": "identity"})
            with urllib.request.urlopen(request, timeout=60) as response:
                value = response.headers.get("Content-Length")
                if value is None or not value.isdigit():
                    raise AcquisitionError("Individual audio Content-Length unavailable; bulk fallback is disabled")
                size = int(value)
                etag = response.headers.get("ETag")
            if not 44 <= size <= MAX_CLIP_BYTES:
                raise AcquisitionError("Individual audio size is outside the allowed 44-byte to 8-MB bounds")
            return {"selection": selection, "url": url, "bytes": size, "etag": etag}
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def validate_audio(path: Path, expected_size: int) -> dict:
    if path.stat().st_size != expected_size:
        raise AcquisitionError("Individual audio size differs from the preflight inventory")
    signal, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if sample_rate != 16000 or signal.shape[1] != 1 or len(signal) == 0 or not np.isfinite(signal).all():
        raise AcquisitionError("Audio failed 16-kHz mono finite-sample decoding validation")
    pcm, _ = sf.read(path, dtype="int16", always_2d=True)
    info = sf.info(path)
    return {"encoded_sha256": sha256_file(path),
            "pcm_sha256": hashlib.sha256(pcm.astype("<i2", copy=False).tobytes()).hexdigest(),
            "duration_seconds": len(signal) / sample_rate,
            "sample_rate": sample_rate, "channels": signal.shape[1],
            "audio_format": info.format, "audio_subtype": info.subtype,
            "bytes": expected_size}


def download_clip(item: dict) -> dict:
    selection, expected_size = item["selection"], item["bytes"]
    destination = destination_for(selection)
    partial = destination.with_suffix(".wav.incomplete")
    cache_path = destination.with_suffix(".cache.json")
    identity = {"revision": REVISION, "global_row_index": selection["global_row_index"],
                "text_sha256": selection["text_sha256"], "expected_bytes": expected_size, "etag": item["etag"]}
    if cache_path.exists() and destination.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        if cache.get("identity") == identity and sha256_file(destination) == cache.get("audio", {}).get("encoded_sha256"):
            audio = validate_audio(destination, expected_size)
            return {**selection, **audio, "audio_filepath": destination.relative_to(ROOT).as_posix(), "cache_reused": True}
    if cache_path.exists() and partial.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        if cache.get("identity") != identity:
            partial.unlink()
    save_json(cache_path, {"identity": identity, "status": "downloading"})
    for attempt in range(4):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > expected_size:
                partial.unlink()
                offset = 0
            if offset < expected_size:
                headers = {"Accept-Encoding": "identity"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                    if item["etag"]:
                        headers["If-Range"] = item["etag"]
                request = urllib.request.Request(item["url"], headers=headers)
                with urllib.request.urlopen(request, timeout=90) as response:
                    if offset and response.status == 206:
                        content_range = response.headers.get("Content-Range", "")
                        if not content_range.startswith(f"bytes {offset}-") or not content_range.endswith(f"/{expected_size}"):
                            raise AcquisitionError("Audio resume Content-Range differs from the pinned preflight size")
                    elif response.status == 200:
                        offset = 0
                    else:
                        raise AcquisitionError("Unexpected HTTP status while downloading individual audio")
                    mode = "ab" if offset else "wb"
                    with partial.open(mode) as target:
                        written = offset
                        while block := response.read(128 * 1024):
                            increment("audio_transfer_bytes", len(block))
                            written += len(block)
                            if written > expected_size:
                                raise AcquisitionError("Audio response exceeded the inventoried Content-Length")
                            target.write(block)
            audio = validate_audio(partial, expected_size)
            partial.replace(destination)
            save_json(cache_path, {"identity": identity, "status": "verified", "audio": audio})
            return {**selection, **audio, "audio_filepath": destination.relative_to(ROOT).as_posix(), "cache_reused": False}
        except Exception as error:
            if isinstance(error, AcquisitionError) and partial.exists() and partial.stat().st_size >= expected_size:
                partial.unlink()
            if isinstance(error, urllib.error.HTTPError) and error.code in {401, 403}:
                # Refresh an expired signed URL without persisting or displaying it.
                fresh = metadata_page(selection["global_row_index"], length=1)
                item["url"] = validated_audio_url(selection, fresh[selection["global_row_index"]])
            if attempt == 3:
                raise AcquisitionError(f"Individual audio row {selection['global_row_index']} failed: {safe_error(error)}") from None
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def extract_cached_sasr(shard: str, selection: list[dict]) -> list[dict]:
    source = (SASR_DIRECTORY / shard).resolve()
    if not source.is_relative_to(SASR_DIRECTORY) or not source.exists() or source.suffix != ".parquet":
        raise AcquisitionError("Selected SASR source shard is not present in the private local cache")
    selected = {row["row_index"]: row for row in selection}
    completed = []
    row_index = 0
    for batch in pq.ParquetFile(source).iter_batches(batch_size=8, columns=["audio", "transcript"]):
        for row in batch.to_pylist():
            frozen = selected.get(row_index)
            row_index += 1
            if frozen is None:
                continue
            if row["transcript"] != source_reference(frozen):
                raise AcquisitionError("Cached SASR transcript differs from its frozen pinned selection")
            source_path = frozen.get("source_audio_path")
            if source_path is not None and row["audio"].get("path") != source_path:
                raise AcquisitionError("Cached SASR audio filename differs from the text-first selection")
            encoded = row["audio"]["bytes"]
            destination = destination_for(frozen)
            source_digest = hashlib.sha256(encoded).hexdigest()
            reused = destination.exists() and sha256_file(destination) == source_digest
            if not reused:
                partial = destination.with_suffix(".wav.incomplete")
                partial.write_bytes(encoded)
                partial.replace(destination)
            audio = validate_audio(destination, len(encoded))
            completed.append({**frozen, **audio, "audio_filepath": destination.relative_to(ROOT).as_posix(),
                "cache_reused": reused, "network_audio_bytes": 0})
    if len(completed) != len(selection):
        raise AcquisitionError("A selected SASR local row index is absent from its cached shard")
    return completed


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True,
                        help="Frozen controller-private dev/blind selection manifests; repeat for both.")
    parser.add_argument("--selection-lock", type=Path,
                        default=ROOT / ".arena-private/curation/evaluation-selection.lock.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-bytes", type=int, default=1_000_000_000,
                        help="Abort before missing-audio transfer when the total expected size exceeds this bound.")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or args.max_bytes < 1 or args.max_bytes > 1_000_000_000:
        parser.error("--workers must be 1..8 and --max-bytes must be 1..1000000000")
    selection, manifests = load_manifests(args.manifest)
    lock_contents = args.selection_lock.read_bytes()
    selection_lock = json.loads(lock_contents)
    if selection_lock.get("source_ids_frozen") is not True or selection_lock.get("selection", {}).get("audio_download_approved") is not True:
        raise AcquisitionError("The curator has not frozen and approved these source identities for audio acquisition")
    locked_manifests = {entry["path"]: entry["sha256"] for entry in selection_lock["manifests"].values()}
    if {entry["path"]: entry["sha256"] for entry in manifests} != locked_manifests:
        raise AcquisitionError("Selection manifest paths or content hashes differ from the frozen curator lock")
    remote_selection = [row for row in selection if row["repo_id"] == REPO]
    local_selection = [row for row in selection if row["repo_id"] == SASR_REPO]
    local_shards = {}
    for row in local_selection:
        local_shards.setdefault(row["source_shard"], []).append(row)
    for shard in local_shards:
        path = (SASR_DIRECTORY / shard).resolve()
        if not path.is_relative_to(SASR_DIRECTORY) or not path.exists():
            raise AcquisitionError("Selected SASR shard is missing from the local cache; network fallback is disabled")
    text_inventory = json.loads((ROOT / ".arena-private/curation/remote-text-index.json").read_text(encoding="utf-8"))
    full_shards = [{"path": item["file"], "bytes": item["full_shard_bytes"], "sha256": item["sha256"]}
                   for item in text_inventory["transfer"] if item["file"].startswith(SUBSET + "/")]
    full_part4_bytes = sum(item["bytes"] for item in full_shards)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": 1, "repository": REPO, "revision": REVISION, "subset": SUBSET,
        "local_repository": SASR_REPO, "local_repository_revision": SASR_REVISION,
        "expected_clips": len(selection), "selection_manifests": manifests,
        "selection_lock_sha256": hashlib.sha256(lock_contents).hexdigest(),
        "expected_remote_part4_clips": len(remote_selection), "expected_cached_sasr_clips": len(local_selection),
        "status": "metadata_preflight", "complete": False, "approved_for_evaluation": False,
        "full_audio_shards_downloaded": 0, "max_expected_audio_bytes": args.max_bytes,
        "sasr_network_audio_bytes": 0,
        "full_part4_audio_shard_bytes": full_part4_bytes,
        "fallback_requires_parent_approval": True,
        "fallback_full_shard_inventory": full_shards,
        "verification": "Exact transcript match to frozen pinned text; URL-bound immutable revision for remote clips, cached Parquet identity for SASR; local audio hashes and decode validation. No upstream individual-audio checksum is published.",
        "limitations": ["Text-selected candidates retain curator review/provenance flags; this acquisition does not approve evaluation splits.",
                        "Private directories require explicit exclusion from experiment environments."]}
    save_json(REPORT_PATH, report)
    try:
        pages = sorted({(row["global_row_index"] // 100) * 100 for row in remote_selection})
        served_rows = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for page in pool.map(metadata_page, pages):
                served_rows.update(page)
        urls = [(row, validated_audio_url(row, served_rows.get(row["global_row_index"], {}))) for row in remote_selection]
        print(f"METADATA VERIFIED: {len(urls)} selected rows match pinned transcripts and revision-bound audio paths", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            probes = list(pool.map(lambda pair: probe_audio(*pair), urls))
        expected_bytes = sum(item["bytes"] for item in probes)
        report.update({"expected_missing_audio_bytes": expected_bytes, "metadata_response_bytes": COUNTERS["metadata_response_bytes"],
                       "individual_audio_urls_revision_verified": True, "all_remote_selected_transcripts_matched": True,
                       "audio_bytes_saved_vs_full_part4_shards": full_part4_bytes - expected_bytes})
        # Inventory contains hashes/row identities and exact sizes, never signed URLs or transcript text.
        plan = {**report, "files": [{"global_row_index": item["selection"]["global_row_index"],
                "text_sha256": item["selection"]["text_sha256"], "bytes": item["bytes"]} for item in probes]}
        save_json(PRIVATE / "acquisition-plan.json", plan)
        save_json(REPORT_PATH, report)
        if expected_bytes > args.max_bytes:
            raise AcquisitionError(f"Selection requires {expected_bytes:,} bytes, exceeding the {args.max_bytes:,}-byte cap; revise selection before transfer")
        print(f"PREFLIGHT COMPLETE: {len(remote_selection)} missing individual clips, {expected_bytes:,} expected network audio bytes; {len(local_selection)} clips reused from local SASR shards", flush=True)
        if args.preflight_only:
            report["status"] = "preflight_complete"
            save_json(REPORT_PATH, report)
            return
        report["status"] = "downloading"
        save_json(REPORT_PATH, report)
        completed, failures = [], []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(extract_cached_sasr, shard, rows): {"kind": "local", "rows": rows}
                       for shard, rows in local_shards.items()}
            futures.update({pool.submit(download_clip, item): {"kind": "remote", "rows": [item["selection"]]} for item in probes})
            for future in concurrent.futures.as_completed(futures):
                try:
                    result = future.result()
                    completed.extend(result if isinstance(result, list) else [result])
                except Exception as error:
                    failures.extend({"repo_id": row["repo_id"], "global_row_index": row["global_row_index"], "error": safe_error(error)}
                                    for row in futures[future]["rows"])
                if (len(completed) + len(failures)) % 25 == 0 or len(completed) + len(failures) == len(selection):
                    report.update({"verified_clips": len(completed), "failed_clips": len(failures),
                        "audio_transfer_bytes": COUNTERS["audio_transfer_bytes"],
                        "verified_audio_bytes": sum(row["bytes"] for row in completed)})
                    save_json(REPORT_PATH, report)
                    print(f"AUDIO VERIFIED: {len(completed)}/{len(selection)} clips, {report['verified_audio_bytes']:,} bytes; failures {len(failures)}", flush=True)
        for partition in ["dev", "blind"]:
            records = sorted((row for row in completed if row["evaluation_partition"] == partition), key=lambda row: (row["repo_id"], row["global_row_index"]))
            output_path = PRIVATE / partition / "manifest.jsonl"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            write_jsonl(output_path, records)
        partitions = {}
        for row in completed:
            partitions.setdefault(row["evaluation_partition"], set()).add(row["pcm_sha256"])
        partition_names = sorted(partitions)
        cross_partition = set()
        for first_index, first in enumerate(partition_names):
            for second in partition_names[first_index + 1:]:
                cross_partition.update(partitions[first] & partitions[second])
        report.update({"complete": not failures and len(completed) == len(selection),
            "status": "verified" if not failures else "partial_failure", "failed_clips": len(failures),
            "verified_clips": len(completed), "verified_audio_bytes": sum(row["bytes"] for row in completed),
            "audio_transfer_bytes": COUNTERS["audio_transfer_bytes"], "metadata_response_bytes": COUNTERS["metadata_response_bytes"],
            "cached_clips_reused": sum(row["cache_reused"] for row in completed),
            "part4_individual_clips_downloaded": sum(row["repo_id"] == REPO for row in completed),
            "sasr_cached_clips_extracted": sum(row["repo_id"] == SASR_REPO for row in completed),
            "all_selected_transcripts_matched": len(completed) == len(selection) and not failures,
            "duration_hours": sum(row["duration_seconds"] for row in completed) / 3600,
            "cross_partition_identical_pcm_count": len(cross_partition),
            "partitions": {name: {"clips": sum(row["evaluation_partition"] == name for row in completed),
                "hours": sum(row["duration_seconds"] for row in completed if row["evaluation_partition"] == name) / 3600,
                "sasr_clips": sum(row["evaluation_partition"] == name and row["repo_id"] == SASR_REPO for row in completed),
                "part4_clips": sum(row["evaluation_partition"] == name and row["repo_id"] == REPO for row in completed)} for name in partition_names},
            "dev_audio_manifest": ".arena-private/evaluation-audio/dev/manifest.jsonl",
            "blind_audio_manifest": ".arena-private/evaluation-audio/blind/manifest.jsonl"})
        save_json(PRIVATE / "controller-acquisition-report.json", {**report, "failures": failures})
        save_json(REPORT_PATH, report)
        if failures:
            raise AcquisitionError(f"{len(failures)} individual audio acquisitions failed; controller report records safe diagnostics")
        if cross_partition:
            raise AcquisitionError(f"Acquisition completed but {len(cross_partition)} identical PCM hashes cross candidate partitions; curator revision required")
        print(json.dumps(report, indent=2), flush=True)
    except Exception as error:
        report.update({"status": "blocked", "complete": False, "blocker": safe_error(error),
            "audio_transfer_bytes": COUNTERS["audio_transfer_bytes"], "metadata_response_bytes": COUNTERS["metadata_response_bytes"]})
        save_json(REPORT_PATH, report)
        raise SystemExit(safe_error(error)) from None


if __name__ == "__main__":
    main()
