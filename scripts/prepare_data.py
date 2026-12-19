"""Validate audio, audit exact overlap and prepare a reproducible candidate sample.

This deliberately does not produce an approved train/dev/test split when speaker
or recording provenance is absent. SASRBench stays in controller-only storage.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import re
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

from download_assets import ROOT, save_json

BENCH = ROOT / ".arena-private/raw/sasrbench/data"
TRAIN = ROOT / "data/raw/meralion/ASR-PART3-Train"


def spoken_text(text: str) -> str:
    """Remove annotation-only speaker labels while preserving spoken content."""
    return re.sub(r"\s+", " ", re.sub(r"<Speaker\d+>\s*:", " ", text,
                                      flags=re.IGNORECASE)).strip()


def words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[^\W_]+", spoken_text(text).casefold(), flags=re.UNICODE))


def ngrams(tokens: tuple[str, ...], size: int = 12):
    for offset in range(len(tokens) - size + 1):
        yield tokens[offset:offset + size]


def rows(directory: Path, audio_column: str, text_column: str):
    for shard in sorted(directory.glob("*.parquet")):
        index = 0
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=8):
            for row in batch.to_pylist():
                yield shard, index, row[audio_column], row[text_column]
                index += 1


def decode(audio: dict) -> tuple[bytes, str, float]:
    encoded = audio["bytes"]
    if not encoded:
        raise ValueError("Missing embedded audio")
    signal, sample_rate = sf.read(io.BytesIO(encoded), dtype="int16", always_2d=True)
    if sample_rate != 16000 or signal.shape[1] != 1 or len(signal) == 0:
        raise ValueError(f"Invalid audio: sample rate {sample_rate}, shape {signal.shape}")
    pcm = signal.astype("<i2", copy=False).tobytes()
    fingerprint = hashlib.sha256(pcm).hexdigest()
    return encoded, fingerprint, len(signal) / sample_rate


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=7.5)
    args = parser.parse_args()
    if not 5 <= args.hours <= 10:
        parser.error("--hours must be between 5 and 10")
    if len(list(BENCH.glob("*.parquet"))) != 4:
        raise SystemExit("The complete four-shard SASRBench download is required for auditing")
    benchmark_audio, benchmark_text, benchmark_ngrams = set(), set(), set()
    benchmark_index = []
    benchmark_duration = 0.0
    benchmark_paths = 0
    for shard, index, audio, text in rows(BENCH, "audio", "transcript"):
        _, fingerprint, duration = decode(audio)
        benchmark_audio.add(fingerprint)
        tokens = words(text)
        benchmark_text.add(tokens)
        benchmark_ngrams.update(ngrams(tokens))
        benchmark_duration += duration
        benchmark_paths += bool(audio.get("path"))
        benchmark_index.append({"source_shard": shard.relative_to(ROOT).as_posix(),
            "row_index": index, "source_audio_path": audio.get("path"),
            "pcm_sha256": fingerprint, "duration_seconds": duration})
    if len(benchmark_index) != 3747:
        raise ValueError(f"Unexpected benchmark row count: {len(benchmark_index)}")
    write_jsonl(ROOT / ".arena-private/benchmark-index.jsonl", benchmark_index)
    print(f"Validated {len(benchmark_index)} benchmark clips; transcripts remain private", flush=True)

    counters = Counter()
    source_duration = 0.0
    source_seen = set()
    candidates = []
    for shard, index, audio, text in rows(TRAIN, "context", "answer"):
        encoded, fingerprint, duration = decode(audio)
        counters["source_rows"] += 1
        counters["source_rows_with_audio_path"] += bool(audio.get("path"))
        source_duration += duration
        source_text = text
        text = spoken_text(text)
        tokens = words(text)
        reasons = []
        if fingerprint in source_seen:
            reasons.append("duplicate_source_pcm")
        source_seen.add(fingerprint)
        if fingerprint in benchmark_audio:
            reasons.append("exact_benchmark_pcm_match")
        if tokens in benchmark_text:
            reasons.append("exact_benchmark_transcript_match")
        if any(gram in benchmark_ngrams for gram in ngrams(tokens)):
            reasons.append("benchmark_12_token_overlap")
        if not text.strip() or not tokens:
            reasons.append("empty_transcript")
        if not 0.1 <= duration <= 30.0:
            reasons.append("duration_outside_0.1_to_30_seconds")
        if reasons:
            counters.update(reasons)
            counters["excluded_rows"] += 1
            continue
        candidates.append({"source_shard": shard.relative_to(ROOT).as_posix(),
            "row_index": index, "source_audio_path": audio.get("path"),
            "pcm_sha256": fingerprint, "duration_seconds": duration, "text": text,
            "source_text": source_text})
    # Deterministic content order, independent of download completion order.
    candidates.sort(key=lambda row: hashlib.sha256(f"20261219:{row['pcm_sha256']}".encode()).digest())
    selected, selected_duration = [], 0.0
    for candidate in candidates:
        if selected_duration >= args.hours * 3600:
            break
        selected.append(candidate)
        selected_duration += candidate["duration_seconds"]
    enough = selected_duration >= args.hours * 3600
    wanted = {(row["source_shard"], row["row_index"]): row for row in selected}
    audio_dir = ROOT / "data/prepared/candidates/audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for shard, index, audio, _ in rows(TRAIN, "context", "answer"):
        candidate = wanted.get((shard.relative_to(ROOT).as_posix(), index))
        if candidate is None:
            continue
        destination = audio_dir / f"{candidate['pcm_sha256']}.wav"
        if not destination.exists():
            destination.write_bytes(audio["bytes"])
        candidate["audio_filepath"] = destination.relative_to(ROOT).as_posix()
        candidate["speaker_id"] = None
        candidate["recording_id"] = None
    write_jsonl(ROOT / "data/prepared/candidates/train-candidate.jsonl", selected)
    report = {
        "schema_version": 1,
        "approved_for_training": False,
        "speaker_disjoint_verified": False,
        "recording_disjoint_verified": False,
        "blockers": [
            "MERaLiON exposes no speaker_id or recording_id columns; source audio paths must be mapped to original NSC provenance.",
            "Waveform identity and text overlap checks do not establish speaker separation or rule out resegmented/re-recorded audio.",
            "Private storage is a local staging convention. Future experiment environments must receive explicit mounts that exclude .arena-private, raw data and controller scripts.",
        ],
        "training_source": {"repository": "MERaLiON/Multitask-National-Speech-Corpus-v1",
            "subset": "ASR-PART3-Train", "downloaded_shards": len(list(TRAIN.glob('*.parquet'))),
            "decoded_hours": source_duration / 3600, **dict(counters)},
        "candidate_sample": {"rows": len(selected), "hours": selected_duration / 3600,
            "target_hours": args.hours, "target_reached": enough,
            "manifest": "data/prepared/candidates/train-candidate.jsonl",
            "sampling": "SHA-256 order of 20261219:<PCM fingerprint> after exclusions",
            "label_preparation": "Annotation-only <SpeakerN>: tags removed from text; unmodified answer preserved in source_text"},
        "benchmark": {"repository": "mjwong/SASRBench-v1", "rows": len(benchmark_index),
            "hours": benchmark_duration / 3600, "downloaded_shards": 4,
            "rows_with_audio_paths": benchmark_paths,
            "reserved_for": "controller-managed benchmark source; current curated development/blind partitions are defined in artifacts/transcript-curation-report.json"},
        "overlap_checks": {"complete": True, "methods": ["16 kHz mono int16 PCM digest identity",
            "normalized transcript identity", "shared normalized 12-token spans (conservative exclusion)"],
            "exact_pcm_overlap_rows": counters["exact_benchmark_pcm_match"],
            "exact_transcript_overlap_rows": counters["exact_benchmark_transcript_match"],
            "shared_12_token_span_rows": counters["benchmark_12_token_overlap"],
            "scope": "All downloaded MERaLiON rows versus all SASRBench rows; counts refer to source rows before sampling"},
        "audio_validation": {"sample_rate": 16000, "channels": 1, "all_downloaded_audio_decoded": True},
    }
    save_json(ROOT / "artifacts/data-report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if not enough:
        raise SystemExit("Insufficient non-overlapping candidate audio; download more deterministic source shards")


if __name__ == "__main__":
    main()
