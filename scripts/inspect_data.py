"""Inspect source schemas and audio provenance without displaying transcripts."""
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def inspect(directory: Path, audio_column: str) -> dict:
    paths = sorted(directory.rglob("*.parquet"))
    result = {"shards": len(paths), "rows": 0, "audio_path_examples": [], "schemas": []}
    for path in paths:
        parquet = pq.ParquetFile(path)
        result["rows"] += parquet.metadata.num_rows
        schema = str(parquet.schema_arrow)
        if schema not in result["schemas"]:
            result["schemas"].append(schema)
        for batch in parquet.iter_batches(batch_size=4):
            for audio in batch.column(audio_column).to_pylist():
                audio_path = audio.get("path")
                if len(result["audio_path_examples"]) < 8:
                    info = sf.info(io.BytesIO(audio["bytes"]))
                    result["audio_path_examples"].append({"path": audio_path,
                        "sample_rate": info.samplerate, "channels": info.channels,
                        "duration": info.duration, "format": info.format, "subtype": info.subtype})
            break
    return result


if __name__ == "__main__":
    for name, path, column in [
        ("meralion", ROOT / "data/raw/meralion/ASR-PART3-Train", "context"),
        ("sasrbench", ROOT / ".arena-private/raw/sasrbench/data", "audio"),
    ]:
        print(json.dumps({"dataset": name, **inspect(path, column)}, indent=2))
