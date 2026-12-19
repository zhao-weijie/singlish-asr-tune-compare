"""Freeze and score the private exploratory dev and paired-blind ASR samples."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".arena-private"
AUDIO = PRIVATE / "evaluation-audio"
RUN = PRIVATE / "evaluation-run"
LOCK = RUN / "sample.lock.json"
SEED = "20261219:exploratory-eval-v1"
SCORING_VERSION = "nfc-casefold-han-characters-v1"
CONTROL = "english_dominant_vernacular_control"
QUOTAS = {CONTROL: 50, "han_latin_mixed_script": 35,
          "tamil_latin_mixed_script": 10, "english_malay_lexical_candidate": 5}
SOURCES = {
    "MERaLiON/Multitask-National-Speech-Corpus-v1": ("d169debbce4a2dc07f7293360d3eed33c06793b9", "ASR-PART4-Test"),
    "mjwong/SASRBench-v1": ("175811c37cfb2d1893f304d62b9c0249bbb4b2f6", "test"),
}
BASELINE = {"model_id": "whisper-tiny-baseline", "label": "Whisper-tiny (base model)",
            "checkpoint_path": "artifacts/models/whisper-tiny",
            "model_revision": "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"}
DECODE_SETTINGS = {"max_new_tokens": 256, "do_sample": False, "task": "transcribe"}
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f\U00030000-\U000323af]")


class EvaluationError(RuntimeError):
    pass


def check(condition, message):
    if not condition:
        raise EvaluationError(message)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode()


def write_new(path: Path, value):
    contents = json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(contents)
        stream.flush()
        os.fsync(stream.fileno())


def read_json(path: Path):
    return json.loads(path.read_bytes())


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def identity(row: dict) -> str:
    return f"{row['repo_id']}@{row['revision']}:{row['subset']}:{row['global_row_index']}"


def tokenize(text: str) -> list[str]:
    tokens, word = [], []
    for char in unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold()):
        if HAN.fullmatch(char) or char.isspace() or unicodedata.category(char).startswith("P"):
            if word:
                tokens.append("".join(word))
                word.clear()
            if HAN.fullmatch(char):
                tokens.append(char)
        else:
            word.append(char)
    if word:
        tokens.append("".join(word))
    return tokens


def edit_distance(reference: list[str], prediction: list[str]) -> int:
    previous = list(range(len(prediction) + 1))
    for index, target in enumerate(reference, 1):
        current = [index]
        for column, actual in enumerate(prediction, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (target != actual)))
        previous = current
    return previous[-1]


def select_rows(rows: list[dict], split: str) -> list[dict]:
    selected = []
    for stratum, quota in QUOTAS.items():
        group = [row for row in rows if row["curation_stratum"] == stratum]
        group.sort(key=lambda row: (digest(f"{SEED}:{split}:{identity(row)}".encode()), identity(row)))
        check(len(group) >= quota, "Insufficient stratum quota")
        selected.extend(group[:quota])
    return selected


def read_population(split: str, curator: dict) -> list[dict]:
    original = curator["manifests"][split]
    source_path = (ROOT / original["path"]).resolve()
    check(source_path.is_relative_to(PRIVATE), "Curator source must be private")
    check(file_hash(source_path) == original["sha256"], "Curator source manifest hash differs")
    originals = {identity(row): row for row in read_jsonl(source_path)}
    path = AUDIO / split / "manifest.jsonl"
    rows = read_jsonl(path)
    check(len(rows) == len(originals) == 500, "Expected all 500 curated clips per split")
    seen = set()
    for row in rows:
        clip_id = identity(row)
        check(clip_id not in seen and clip_id in originals, "Duplicate or unknown source row")
        seen.add(clip_id)
        check(SOURCES.get(row["repo_id"]) == (row["revision"], row["subset"]), "Source revision differs")
        check(row["evaluation_partition"] == split and row["curation_partition"] == split, "Source split differs")
        check(row["selection_manifest"] == original["path"] and row["selection_manifest_sha256"] == original["sha256"], "Source manifest provenance differs")
        check(all(row.get(key) == value for key, value in originals[clip_id].items()), "Row differs from frozen curator selection")
        check(digest(row["text"].encode()) == row["text_sha256"] and
              digest(row["raw_source_text"].encode()) == row["source_text_sha256"], "Source transcript hash differs")
        check(bool(tokenize(row["scoring_text"])), "Empty scoring reference")
        check(row["curation_stratum"] in QUOTAS, "Unknown stratum")
    return rows


def verify_disjoint(left: list[dict], right: list[dict]):
    for key in ("text_sha256", "source_text_sha256", "pcm_sha256", "encoded_sha256",
                "inferred_conversation_family", "text_leakage_group"):
        left_set = {row[key] for row in left if row.get(key)}
        right_set = {row[key] for row in right if row.get(key)}
        check(not left_set & right_set, f"Development/blind overlap in {key}")
    check(not {identity(row) for row in left} & {identity(row) for row in right}, "Development/blind source ID overlap")
    left_references = {tuple(tokenize(row["scoring_text"])) for row in left}
    right_references = {tuple(tokenize(row["scoring_text"])) for row in right}
    check(not left_references & right_references, "Development/blind normalized scoring reference overlap")


def audio_path(row: dict, split: str) -> Path:
    path = (ROOT / row["audio_filepath"]).resolve()
    check(path.is_relative_to(AUDIO / split / "audio"), "Audio outside its private split")
    check(path.stat().st_size == row["bytes"] and file_hash(path) == row["encoded_sha256"], "Encoded audio differs from acquisition hash")
    check(row["sample_rate"] == 16000 and row["channels"] == 1 and 0 < row["duration_seconds"] <= 30, "Clip violates serving audio constraints")
    return path


def freeze():
    check(not RUN.exists() or not any(RUN.iterdir()), "Evaluation already frozen or results present")
    curator_path = PRIVATE / "curation/evaluation-selection.lock.json"
    curator = read_json(curator_path)
    check(curator["source_ids_frozen"] is True, "Curator identities are not frozen")
    report = read_json(AUDIO / "controller-acquisition-report.json")
    check(report["complete"] is True and report["cross_partition_identical_pcm_count"] == 0 and
          report["selection_lock_sha256"] == file_hash(curator_path), "Acquisition verification failed")
    populations = {split: read_population(split, curator) for split in ("dev", "blind")}
    verify_disjoint(populations["dev"], populations["blind"])
    sample = {"schema_version": 1, "seed": SEED, "scoring_version": SCORING_VERSION,
              "quotas": QUOTAS, "decoding": DECODE_SETTINGS, "baseline": BASELINE,
              "curator_lock_sha256": file_hash(curator_path),
              "approval_scope": "User-approved exploratory split evaluation; speaker/recording separation unverified; public release rights separate.",
              "splits": {}}
    for split, population in populations.items():
        selected = select_rows(population, split)
        for row in selected:
            audio_path(row, split)
        ids = [identity(row) for row in selected]
        sample["splits"][split] = {
            "manifest_sha256": file_hash(AUDIO / split / "manifest.jsonl"),
            "ids_sha256": digest(json_bytes(ids)), "ids": ids,
            "audio_sha256": {identity(row): row["encoded_sha256"] for row in selected},
            "seconds": sum(row["duration_seconds"] for row in selected),
        }
    write_new(LOCK, sample)
    print(f"Frozen {sum(sum(QUOTAS.values()) for _ in populations)} clips; lock SHA-256 {file_hash(LOCK)}", flush=True)


def load_sample(split: str, frozen: dict) -> list[dict]:
    check(frozen["seed"] == SEED and frozen["quotas"] == QUOTAS and frozen["scoring_version"] == SCORING_VERSION and
          frozen["decoding"] == DECODE_SETTINGS and frozen["baseline"] == BASELINE, "Evaluation rules differ from freeze")
    path = AUDIO / split / "manifest.jsonl"
    lock = frozen["splits"][split]
    check(file_hash(PRIVATE / "curation/evaluation-selection.lock.json") == frozen["curator_lock_sha256"],
          "Curator lock differs from sample freeze")
    check(file_hash(path) == lock["manifest_sha256"], "Audio manifest has changed after freeze")
    check(digest(json_bytes(lock["ids"])) == lock["ids_sha256"], "Frozen IDs hash differs")
    population = read_jsonl(path)
    selected = select_rows(population, split)
    check([identity(row) for row in selected] == lock["ids"], "Frozen identities differ from deterministic sample")
    for row in selected:
        check(lock["audio_sha256"][identity(row)] == row["encoded_sha256"], "Frozen audio hash differs")
        audio_path(row, split)
    return selected


def checkpoint_identity(configuration: dict) -> dict:
    path = (ROOT / configuration["checkpoint_path"]).resolve()
    check(path.is_dir(), "Checkpoint directory is missing")
    check(configuration.get("model_revision") and configuration.get("model_id"), "Checkpoint needs immutable provenance and an ID")
    files = {file.name: file_hash(file) for file in sorted(path.iterdir()) if file.is_file() and
             (file.suffix in {".safetensors", ".json", ".txt", ".md"} or file.name in {"LICENSE", "NOTICE"})}
    required = {"model.safetensors", "config.json", "generation_config.json", "tokenizer.json"}
    processor_configs = {"preprocessor_config.json", "processor_config.json"}
    check(required.issubset(files) and bool(processor_configs.intersection(files)),
          "Incomplete reloadable checkpoint")
    if configuration == BASELINE:
        repositories = read_json(ROOT / "config/assets.lock.json")["repositories"]
        source = next((row for row in repositories
                       if row["repo_id"] == "openai/whisper-tiny"
                       and row["revision"] == BASELINE["model_revision"]), None)
        check(source is not None, "Baseline revision is missing from the asset lock")
        expected = {row["path"]: row["sha256"] or row["git_blob_sha1"] for row in source["files"]}
        for name, sha256 in files.items():
            check(name in expected, "Baseline has a file outside the pinned download inventory")
            pinned = expected[name]
            if len(pinned) == 64:
                actual = sha256
            else:
                data = (path / name).read_bytes()
                actual = hashlib.sha1(f"blob {len(data)}\x00".encode() + data).hexdigest()
            check(actual == pinned, "Baseline file differs from pinned download inventory")
    return {"model_id": configuration["model_id"], "model_revision": configuration["model_revision"],
            "files_sha256": files, "checkpoint_sha256": digest(json_bytes(files))}


def summarize_scores(rows: list[dict]) -> dict:
    totals = defaultdict(lambda: {"clips": 0, "reference_tokens": 0, "edits": 0})
    for row in rows:
        for category in ("overall", row["stratum"]):
            totals[category]["clips"] += 1
            totals[category]["reference_tokens"] += row["reference_tokens"]
            totals[category]["edits"] += row["edits"]
    for total in totals.values():
        total["error_rate"] = total["edits"] / total["reference_tokens"]
    return dict(totals)


def qualifies(baseline: dict, candidate: dict) -> bool:
    for score in (baseline, candidate):
        check(score["scores"] == summarize_scores(score["clips"]), "Invalid score summary")
    check([row["id"] for row in baseline["clips"]] == [row["id"] for row in candidate["clips"]], "Unpaired results")
    check(all((a["stratum"], a["reference_tokens"]) == (b["stratum"], b["reference_tokens"])
              for a, b in zip(baseline["clips"], candidate["clips"])), "Reference counts differ")
    check(Counter(row["stratum"] for row in baseline["clips"]) == QUOTAS, "Incomplete results")
    return (candidate["scores"]["overall"]["edits"] < baseline["scores"]["overall"]["edits"] and
            candidate["scores"][CONTROL]["edits"] <= baseline["scores"][CONTROL]["edits"])


def decoder_settings(configuration: dict) -> dict:
    # Metadata from serialization may vary between releases. The actual generation
    # configuration, including language detection and suppression, must agree.
    metadata = {"_from_model_config", "transformers_version", "_commit_hash", "_original_object_hash"}
    return {key: value for key, value in configuration.items() if key not in metadata}


def transcribe_batch(engine, waveforms, sample_rate: int) -> list[str]:
    if len(waveforms) == 1:
        return [engine.transcribe(waveforms[0])]
    # The API uses the processor defaults, deterministic generation, language
    # autodetection and transcribe task. Only the input batch dimension differs.
    inputs = engine.processor(waveforms, sampling_rate=sample_rate, return_tensors="pt").to(engine.device)
    with engine.torch.inference_mode():
        output = engine.model.generate(**inputs, **DECODE_SETTINGS)
    return engine.processor.batch_decode(output, skip_special_tokens=True)


def run_model(configuration: dict, rows: list[dict], split: str, batch_size: int, device: str, threads: int,
              expected_decoder: dict | None = None) -> dict:
    os.environ["ASR_DEVICE"] = device
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(ROOT))
    import soundfile as sf
    import torch
    import transformers
    from api.main import LocalEngine, decode_audio, SAMPLE_RATE

    transformers.logging.set_verbosity_error()
    torch.set_num_threads(threads)
    artifact = checkpoint_identity(configuration)
    engine = LocalEngine(configuration)
    check(engine.is_multilingual_whisper, "Evaluation requires multilingual Whisper")
    decoder = engine.model.generation_config.to_dict()
    if expected_decoder is not None:
        check(json_bytes(decoder_settings(decoder)) == json_bytes(decoder_settings(expected_decoder)),
              "Candidate generation settings differ from baseline")
    started = time.perf_counter()
    scores = []
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        waveforms = []
        for row in batch:
            data = audio_path(row, split).read_bytes()
            # Verify the actual PCM and use the same waveform decoder as serving.
            pcm, _ = sf.read(io.BytesIO(data), dtype="int16", always_2d=True)
            check(digest(pcm.astype("<i2", copy=False).tobytes()) == row["pcm_sha256"], "Audio PCM differs from acquisition hash")
            waveforms.append(decode_audio(data))
        predictions = transcribe_batch(engine, waveforms, SAMPLE_RATE)
        check(len(predictions) == len(batch), "Decoder returned unexpected batch size")
        for row, predicted in zip(batch, predictions):
            reference = tokenize(row["scoring_text"])
            hypothesis = tokenize(predicted.strip())
            scores.append({"id": identity(row), "stratum": row["curation_stratum"],
                           "reference_tokens": len(reference), "edits": edit_distance(reference, hypothesis)})
        elapsed = time.perf_counter() - started
        print(f"{split} {configuration['model_id']}: {len(scores)}/{len(rows)} in {elapsed:.1f}s", flush=True)
    check(checkpoint_identity(configuration) == artifact, "Checkpoint changed during scoring")
    return {"schema_version": 1, "split": split, "sample_lock_sha256": file_hash(LOCK),
            "decoder_sha256": file_hash(ROOT / "api/main.py"), "scoring_version": SCORING_VERSION,
            "settings": DECODE_SETTINGS, "generation_config": decoder,
            "runtime": {"device": device, "threads": threads, "batch_size": batch_size,
                        "torch": torch.__version__, "transformers": transformers.__version__},
            "artifact": artifact, "clips": scores, "scores": summarize_scores(scores),
            "elapsed_seconds": time.perf_counter() - started}


def read_candidate(path: Path) -> dict:
    path = path.resolve()
    check(path.is_relative_to(PRIVATE), "Candidate release config must be private")
    configuration = read_json(path)
    checkpoint = (ROOT / configuration["checkpoint_path"]).resolve()
    check(checkpoint.is_relative_to(PRIVATE), "Candidate checkpoint must be private")
    check(configuration["model_id"] != BASELINE["model_id"], "Candidate requires distinct model ID")
    return configuration


def check_result(result: dict, split: str, configuration: dict, frozen: dict, args):
    check(result["split"] == split and result["sample_lock_sha256"] == file_hash(LOCK) and
          result["scoring_version"] == SCORING_VERSION and result["settings"] == DECODE_SETTINGS and
          result["decoder_sha256"] == file_hash(ROOT / "api/main.py"), "Development results differ from frozen rules")
    check(result["artifact"] == checkpoint_identity(configuration), "Checkpoint differs from development nominee")
    check([row["id"] for row in result["clips"]] == frozen["splits"][split]["ids"], "Results differ from frozen sample")
    check(result["runtime"]["device"] == args.device and result["runtime"]["batch_size"] == args.batch_size and
          result["runtime"]["threads"] == args.threads, "Runtime differs from prior evaluation")


def evaluate(args):
    frozen = read_json(LOCK)
    baseline_result = RUN / "dev-baseline.json"
    candidate_result = RUN / "dev-candidate.json"
    if args.command == "dev-baseline":
        check(not baseline_result.exists(), "Baseline development result already exists")
        result = run_model(BASELINE, load_sample("dev", frozen), "dev", args.batch_size, args.device, args.threads)
        write_new(baseline_result, result)
        print(json.dumps(result["scores"], indent=2), flush=True)
        return

    candidate = read_candidate(args.candidate)
    baseline = read_json(baseline_result)
    check_result(baseline, "dev", BASELINE, frozen, args)
    if args.command == "dev-candidate":
        check(not candidate_result.exists(), "A development nominee has already been scored")
        result = run_model(candidate, load_sample("dev", frozen), "dev", args.batch_size, args.device, args.threads,
                           expected_decoder=baseline["generation_config"])
        gate = qualifies(baseline, result)
        write_new(candidate_result, result)
        print(json.dumps({"scores": result["scores"], "development_gate_passed": gate}, indent=2), flush=True)
        return

    nominee = read_json(candidate_result)
    check_result(nominee, "dev", candidate, frozen, args)
    check(qualifies(baseline, nominee), "Development gate failed; keep the baseline")
    # Reserve the one allowed paired blind run before opening any blind audio. If
    # this process fails, the marker prevents a second attempt and keeps baseline.
    write_new(RUN / "blind.started.json", {"sample_lock_sha256": file_hash(LOCK),
              "baseline_development_sha256": file_hash(baseline_result),
              "candidate_development_sha256": file_hash(candidate_result),
              "baseline": baseline["artifact"], "candidate": nominee["artifact"]})
    rows = load_sample("blind", frozen)
    baseline_blind = run_model(BASELINE, rows, "blind", args.batch_size, args.device, args.threads,
                               expected_decoder=baseline["generation_config"])
    nominee_blind = run_model(candidate, rows, "blind", args.batch_size, args.device, args.threads,
                              expected_decoder=baseline["generation_config"])
    gate = qualifies(baseline_blind, nominee_blind)
    write_new(RUN / "blind-paired.json", {"baseline": baseline_blind, "candidate": nominee_blind,
              "blind_gate_passed": gate, "rollback_model_id": BASELINE["model_id"],
              "decision": "eligible_pending_release_approval" if gate else "keep_baseline"})
    print(json.dumps({"baseline": baseline_blind["scores"], "candidate": nominee_blind["scores"],
                      "blind_gate_passed": gate}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze")
    for command in ("dev-baseline", "dev-candidate", "blind-paired"):
        mode = commands.add_parser(command)
        if command != "dev-baseline":
            mode.add_argument("--candidate", type=Path, required=True)
        mode.add_argument("--batch-size", type=int, default=4, choices=range(1, 9))
        mode.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        mode.add_argument("--threads", type=int, default=8, choices=range(1, 33))
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
    else:
        evaluate(args)


if __name__ == "__main__":
    try:
        main()
    except EvaluationError as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        # Exception text and tracebacks from inference may contain private source text.
        raise SystemExit(f"Evaluation failed: {type(exc).__name__}") from None
