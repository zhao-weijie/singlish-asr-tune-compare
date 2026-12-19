"""One bounded full fine-tune of the locally staged multilingual Whisper-tiny."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time


BASE_MODEL = "openai/whisper-tiny"
BASE_REVISION = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
BASE_WEIGHTS_SHA256 = "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395"
SAMPLE_RATE = 16000
LEARNING_RATE = 1e-5
WARMUP_STEPS = 10


@dataclass(frozen=True)
class Example:
    audio: Path
    text: str


def read_manifest(manifest: Path, root: Path) -> list[Example]:
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Training root must be a directory")
    examples = []
    with manifest.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            relative_path = Path(row["audio_filepath"])
            if relative_path.is_absolute() or relative_path.drive:
                raise ValueError(f"Absolute audio path on manifest line {line_number}")
            audio = (root / relative_path).resolve()
            if not audio.is_relative_to(root) or not audio.is_file() or audio.suffix.lower() != ".wav":
                raise ValueError(f"Invalid audio file on manifest line {line_number}")
            text = row["text"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Empty training text on manifest line {line_number}")
            examples.append(Example(audio, text))
    if not examples:
        raise ValueError("Training manifest is empty")
    return examples


def shuffled_batches(examples: list[Example], batch_size: int, seed: int):
    rng = random.Random(seed)
    indices = list(range(len(examples)))
    while True:
        rng.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            yield [examples[index] for index in indices[start:start + batch_size]]


def label_ids(token_ids: list[list[int]], decoder_start_id: int, max_length: int) -> list[list[int]]:
    # Whisper's decoder supplies its own start token when shifting these labels.
    # Keep the language, task, no-timestamps and EOS tokens in the targets.
    if any(not ids or ids[0] != decoder_start_id for ids in token_ids):
        raise ValueError("Whisper tokenizer did not emit the decoder start token")
    labels = [ids[1:] for ids in token_ids]
    longest = max(map(len, labels))
    if longest == 0 or longest > max_length:
        raise ValueError("Training transcript token count exceeds Whisper decoder limits")
    return [ids + [-100] * (longest - len(ids)) for ids in labels]


def projected_step_limit(steps: int, elapsed: float, seconds: float, max_steps: int) -> int:
    if elapsed <= 0:
        return max_steps
    return min(max_steps, max(steps, int(seconds / (elapsed / steps))))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def positive_seconds(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--pilot-steps", type=positive_int, default=50)
    parser.add_argument("--max-steps", type=positive_int, default=244)
    parser.add_argument("--seconds", type=positive_seconds, required=True,
                        help="Training loop time budget, excluding model loading and export")
    parser.add_argument("--seed", type=int, default=20261219)
    if (args := parser.parse_args()).pilot_steps > args.max_steps:
        parser.error("--pilot-steps must not exceed --max-steps")
    return args


def train(args: argparse.Namespace) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import numpy as np
    import soundfile as sf
    import torch
    import transformers
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    base = args.base.resolve(strict=True)
    examples = read_manifest(args.manifest, args.root)
    base_weights_hash = sha256(base / "model.safetensors")
    if base_weights_hash != BASE_WEIGHTS_SHA256:
        raise ValueError(f"Base weights do not match {BASE_MODEL} revision {BASE_REVISION}")
    manifest_hash = sha256(args.manifest)
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output must be a new or empty directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % (2**32))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4 if device.type == "cuda" else 8, os.cpu_count() or 1))
    mixed_precision = device.type == "cuda"
    dtype = torch.bfloat16 if mixed_precision and torch.cuda.is_bf16_supported() else torch.float16
    use_scaler = mixed_precision and dtype == torch.float16

    options = {"local_files_only": True, "trust_remote_code": False}
    with (staging / "progress.jsonl").open("w", encoding="utf-8", buffering=1) as progress:
        def emit(event: str, **data) -> None:
            line = json.dumps({"event": event, **data}, allow_nan=False)
            print(line, flush=True)
            progress.write(line + "\n")
            progress.flush()

        emit("loading", device=str(device), rows=len(examples), staging=str(staging),
             base_revision=BASE_REVISION, manifest_sha256=manifest_hash,
             torch_version=str(torch.__version__), transformers_version=transformers.__version__)
        processor = WhisperProcessor.from_pretrained(str(base), **options)
        model = WhisperForConditionalGeneration.from_pretrained(str(base), use_safetensors=True, **options)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        if not getattr(model.generation_config, "is_multilingual", False) or parameter_count >= 50_000_000:
            raise ValueError("Expected multilingual Whisper-tiny under the 50M parameter cap")
        # Singlish's primary language is English. Targets keep the original mixed-language text.
        processor.tokenizer.set_prefix_tokens(language="english", task="transcribe", predict_timestamps=False)
        model.float().to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01,
                                      fused=mixed_precision)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        batches = shuffled_batches(examples, args.batch_size, args.seed)
        emit("training_started", parameter_count=parameter_count, batch_size=args.batch_size,
             pilot_steps=args.pilot_steps, max_steps=args.max_steps, seconds=args.seconds,
             precision=str(dtype) if mixed_precision else "float32", seed=args.seed,
             learning_rate=LEARNING_RATE, warmup_steps=WARMUP_STEPS)

        started = time.monotonic()
        steps = attempts = trained_examples = 0
        step_limit = args.max_steps
        pilot_seconds = None
        total_loss = 0.0
        stop_reason = "step_limit"
        while steps < step_limit:
            if time.monotonic() - started >= args.seconds:
                stop_reason = "time_limit"
                break

            batch = next(batches)
            waveforms = []
            for example in batch:
                signal, sample_rate = sf.read(example.audio, dtype="float32")
                if (sample_rate != SAMPLE_RATE or signal.ndim != 1 or not 0 < len(signal) <= 30 * SAMPLE_RATE
                        or not np.isfinite(signal).all()):
                    raise ValueError(f"Invalid mono 16 kHz audio: {example.audio.name}")
                waveforms.append(signal)
            features = processor.feature_extractor(waveforms, sampling_rate=SAMPLE_RATE,
                                                   return_tensors="pt").input_features.to(device)
            token_ids = processor.tokenizer([example.text for example in batch]).input_ids
            labels = torch.tensor(label_ids(token_ids, model.config.decoder_start_token_id,
                                            model.config.max_target_positions), device=device)
            if time.monotonic() - started >= args.seconds:
                stop_reason = "time_limit"
                break

            attempts += 1
            optimizer.zero_grad(set_to_none=True)
            learning_rate = LEARNING_RATE * min(1.0, (steps + 1) / WARMUP_STEPS)
            optimizer.param_groups[0]["lr"] = learning_rate
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=mixed_precision):
                loss = model(input_features=features, labels=labels, use_cache=False).loss
            loss_value = float(loss.detach())
            if not math.isfinite(loss_value):
                raise RuntimeError("Nonfinite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            if not math.isfinite(grad_norm):
                if not use_scaler:
                    raise RuntimeError("Nonfinite training gradients")
                scaler.update()
                emit("overflow", attempt=attempts, successful_steps=steps, scale=scaler.get_scale())
                continue

            scaler.step(optimizer)
            scaler.update()
            if mixed_precision:
                torch.cuda.synchronize()
            steps += 1
            trained_examples += len(batch)
            total_loss += loss_value
            elapsed = time.monotonic() - started
            emit("step", step=steps, attempt=attempts, loss=loss_value, grad_norm=grad_norm,
                 learning_rate=learning_rate, elapsed_seconds=round(elapsed, 3), examples=trained_examples)
            if steps == args.pilot_steps:
                pilot_seconds = elapsed
                step_limit = projected_step_limit(steps, elapsed, args.seconds, args.max_steps)
                emit("pilot_completed", steps=steps, elapsed_seconds=round(elapsed, 3),
                     seconds_per_step=round(elapsed / steps, 3), projected_total_steps=step_limit)

        training_seconds = time.monotonic() - started
        if steps < args.pilot_steps:
            raise RuntimeError("Training ended before the throughput pilot completed")
        emit("training_finished", steps=steps, stop_reason=stop_reason,
             elapsed_seconds=round(training_seconds, 3), mean_step_loss=total_loss / steps)

        export_started = time.monotonic()
        # Export weights with their original FP32 parameters and keep the baseline generation settings.
        model.save_pretrained(str(staging), safe_serialization=True)
        processor.save_pretrained(str(staging))
        del optimizer, model, scaler
        if mixed_precision:
            torch.cuda.empty_cache()
        if not (staging / "model.safetensors").is_file() or not (staging / "generation_config.json").is_file():
            raise RuntimeError("Incomplete checkpoint export")
        reloaded_processor = WhisperProcessor.from_pretrained(str(staging), **options)
        reloaded_model = WhisperForConditionalGeneration.from_pretrained(str(staging), use_safetensors=True, **options)
        if (sum(parameter.numel() for parameter in reloaded_model.parameters()) != parameter_count
                or reloaded_processor.tokenizer.vocab_size != processor.tokenizer.vocab_size
                or not getattr(reloaded_model.generation_config, "is_multilingual", False)):
            raise RuntimeError("Exported checkpoint failed reload validation")
        model_hash = sha256(staging / "model.safetensors")
        metadata = {"schema_version": 1, "base_model": BASE_MODEL, "base_revision": BASE_REVISION,
                    "base_weights_sha256": base_weights_hash, "manifest_sha256": manifest_hash,
                    "weights_sha256": model_hash, "rows": len(examples), "seed": args.seed,
                    "batch_size": args.batch_size, "training_seconds": training_seconds,
                    "pilot_steps": args.pilot_steps, "pilot_seconds": pilot_seconds,
                    "seconds_budget": args.seconds, "max_steps": args.max_steps,
                    "projected_max_steps": step_limit, "optimizer_steps": steps,
                    "optimizer_attempts": attempts, "examples_seen": trained_examples,
                    "mean_step_loss": total_loss / steps, "stop_reason": stop_reason,
                    "learning_rate": LEARNING_RATE, "warmup_steps": WARMUP_STEPS,
                    "training_language": "en", "training_task": "transcribe",
                    "precision": str(dtype) if mixed_precision else "float32", "device": str(device),
                    "torch_version": str(torch.__version__), "transformers_version": transformers.__version__,
                    "export_seconds": time.monotonic() - export_started, "reload_verified": True}
        (staging / "training_metrics.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        emit("export_verified", steps=steps, weights_sha256=model_hash)

    if output.exists():
        output.rmdir()
    staging.rename(output)
    print(json.dumps({"event": "complete", "output": str(output), "steps": steps}), flush=True)


if __name__ == "__main__":
    train(parse_args())
