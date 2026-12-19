"""Validate checkpoint containers and parameter limits without loading pickle."""
import json
import math
from pathlib import Path
import tarfile

from safetensors import safe_open

from download_assets import ROOT, save_json


def main() -> None:
    models = []
    for path in sorted((ROOT / "artifacts/models").glob("*/model.safetensors")):
        with safe_open(str(path), framework="numpy") as handle:
            parameters = sum(math.prod(handle.get_slice(key).get_shape()) for key in handle.keys())
            tensor_count = len(handle.keys())
        reference = path.parent.name in {"polyglot-lion", "qwen3-asr-0.6b-hf"}
        if not reference and parameters >= 50_000_000:
            raise ValueError(f"Training candidate exceeds parameter limit: {path.parent.name}")
        # Parse every JSON configuration/tokenizer, without executing remote code.
        for configuration in path.parent.glob("*.json"):
            json.loads(configuration.read_text(encoding="utf-8"))
        models.append({"name": path.parent.name, "role": "inference_only" if reference else "training_candidate",
                       "stored_parameters": parameters, "tensors": tensor_count,
                       "directory": path.parent.relative_to(ROOT).as_posix()})
    nemo = ROOT / "artifacts/models/citrinet-256/stt_en_citrinet_256_ls.nemo"
    with tarfile.open(nemo) as archive:
        names = {member.name.removeprefix("./") for member in archive.getmembers() if member.isfile()}
        required = {"model_config.yaml", "model_weights.ckpt", "vocab.txt"}
        if not required <= names:
            raise ValueError(f"Incomplete NeMo archive: {names}")
        models.append({"name": "citrinet-256", "role": "optional_training_candidate",
                       "archive_files": sorted(names), "runtime": "separate NeMo environment"})
    required = {"whisper-tiny", "whisper-tiny.en", "moonshine-tiny", "polyglot-lion", "citrinet-256"}
    found = {model["name"] for model in models}
    if not required <= found or found - required - {"qwen3-asr-0.6b-hf"}:
        raise ValueError(f"Missing or unexpected model checkpoints: {found}")
    save_json(ROOT / "artifacts/model-verification.json", {"complete": True, "models": models,
              "validation": "Hub content digests, safetensors headers, JSON parsing and NeMo archive membership; no inference run."})
    for model in models:
        print(json.dumps(model))


if __name__ == "__main__":
    main()
