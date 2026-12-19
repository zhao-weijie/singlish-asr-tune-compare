"""Controller-only transcript-first code-switching inventory and curation.

Local Parquet projection and HTTP byte ranges deliberately exclude audio bytes.
Labels distinguish script evidence, lexical candidates and human verification.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".arena-private/curation"
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))

import pyarrow.parquet as pq
from huggingface_hub import HfApi

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002fa1f]")
TAMIL = re.compile(r"[\u0b80-\u0bff]")
LATIN = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")
MALAY_FUNCTION_WORDS = {
    "saya", "awak", "anda", "kami", "kita", "mereka", "dia", "yang", "dengan",
    "untuk", "tidak", "bukan", "sudah", "belum", "sedang", "kerana", "tetapi",
    "kepada", "daripada", "sangat", "jangan", "pergi", "mahu", "nak", "boleh",
    "kenapa", "macam", "mana", "bagaimana", "semua", "sebab", "banyak",
}
ENGLISH_ANCHORS = {
    "the", "and", "this", "that", "with", "have", "has", "was", "were", "is",
    "are", "want", "don't", "because", "think", "going", "you", "your", "they",
    "their", "but", "then", "like", "what", "when", "where", "there", "can",
}
SINGLISH_TERMS = {
    "lah", "leh", "lor", "mah", "meh", "sia", "sian", "alamak", "aiyo", "aiyah",
    "paiseh", "kiasu", "kiasee", "shiok", "makan", "kopi", "dabao", "tabao",
    "angmoh", "ang", "moh", "bojio", "jialat", "walao", "wah", "lahh",
}


def spoken_text(text: str) -> str:
    return re.sub(r"<Speaker\d+>\s*:", " ", text, flags=re.IGNORECASE)


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


class HTTPRangeReader(io.RawIOBase):
    """Seekable Parquet source which refuses unbounded/full-file responses."""

    def __init__(self, url: str, size: int):
        super().__init__()
        self.url, self.size, self.position = url, size, 0
        self.network_bytes = 0
        self.requests = 0
        self.cache: dict[tuple[int, int], bytes] = {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        position = offset if whence == io.SEEK_SET else self.position + offset if whence == io.SEEK_CUR else self.size + offset
        if position < 0:
            raise ValueError("Negative position")
        self.position = position
        return position

    def read(self, size=-1):
        size = min(size if size >= 0 else self.size - self.position, self.size - self.position)
        if size <= 0:
            return b""
        if size > 16 * 1024 * 1024:
            raise ValueError(f"Refusing {size:,}-byte read; possible accidental audio projection")
        start = self.position
        key = (start, size)
        if key not in self.cache:
            for attempt in range(4):
                try:
                    request = urllib.request.Request(self.url, headers={
                        "Range": f"bytes={start}-{start + size - 1}",
                        "Accept-Encoding": "identity",
                        "User-Agent": "singlish-transcript-curation/1.0",
                    })
                    with urllib.request.urlopen(request, timeout=45) as response:
                        if response.status != 206:
                            raise ValueError(f"Server did not honor Range: HTTP {response.status}; aborted without reading")
                        content_range = response.headers.get("Content-Range", "")
                        if not content_range.startswith(f"bytes {start}-{start + size - 1}/"):
                            raise ValueError(f"Unexpected Content-Range: {content_range}")
                        value = response.read(size + 1)
                    if len(value) != size:
                        raise ValueError(f"Expected {size} range bytes, received {len(value)}")
                    self.cache[key] = value
                    self.network_bytes += size
                    self.requests += 1
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)
        self.position += size
        return self.cache[key]


def classify(text: str) -> dict:
    text = spoken_text(text)
    tokens = [token.casefold() for token in LATIN.findall(text)]
    token_set = set(tokens)
    has_latin = any(len(token) >= 2 for token in tokens)
    han_chars, tamil_chars = len(HAN.findall(text)), len(TAMIL.findall(text))
    malay_hits = sorted(token_set & MALAY_FUNCTION_WORDS)
    english_hits = sorted(token_set & ENGLISH_ANCHORS)
    labels = []
    if han_chars and has_latin:
        labels.append("han_latin_mixed_script")
    elif han_chars:
        labels.append("han_without_latin_words")
    if tamil_chars and has_latin:
        labels.append("tamil_latin_mixed_script")
    elif tamil_chars:
        labels.append("tamil_without_latin_words")
    if len(malay_hits) >= 2 and len(english_hits) >= 2:
        labels.append("english_malay_lexical_candidate")
    if token_set & SINGLISH_TERMS:
        labels.append("singlish_particles_or_borrowings")
    if not han_chars and not tamil_chars:
        labels.append("latin_or_other_script_only")
    return {"labels": labels, "han_characters": han_chars, "tamil_characters": tamil_chars,
            "latin_words": len(tokens), "malay_lexical_hits": malay_hits,
            "english_anchor_count": len(english_hits),
            "human_verified": False}


def records(table, repo: str, revision: str, subset: str, shard: str, audio_column: str, text_column: str):
    for index, row in enumerate(table.to_pylist()):
        audio = row.get(audio_column) or {}
        text = row[text_column]
        yield {"repo_id": repo, "revision": revision, "subset": subset, "source_shard": shard,
               "row_index": index, "source_audio_path": row.get("path", audio.get("path")), "text": text,
               "text_sha256": hashlib.sha256(text.encode()).hexdigest(), **classify(text)}


def local_rows(directory: Path, repo: dict, subset: str, audio_column: str, text_column: str):
    output = []
    for path in sorted(directory.glob("*.parquet")):
        # Nested column projection never loads the sibling `bytes` audio column.
        table = pq.read_table(path, columns=[text_column, f"{audio_column}.path"])
        shard = path.relative_to(ROOT / repo["destination"]).as_posix()
        output.extend(records(table, repo["repo_id"], repo["revision"], subset, shard, audio_column, text_column))
    if repo["repo_id"] == "mjwong/SASRBench-v1":
        for index, row in enumerate(output):
            row["global_row_index"] = index
    return output


def remote_rows(repo: dict, subsets: list[str]):
    cache = PRIVATE / "remote-text-index.json"
    requested_subsets = sorted(set(subsets))
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        # Older caches predate explicit subset metadata; infer their scope from
        # the indexed rows so the existing Test cache remains reusable.
        cached_subsets = sorted(set(saved.get("subsets", [row["subset"] for row in saved["rows"]])))
        cached_repositories = {row["repo_id"] for row in saved["rows"]}
        cached_repo_id = saved.get("repo_id", repo["repo_id"] if cached_repositories == {repo["repo_id"]} else None)
        if (saved["revision"] == repo["revision"] and saved.get("schema_version") == 2
                and cached_repo_id == repo["repo_id"] and cached_subsets == requested_subsets):
            return [{**row, **classify(row["text"])} for row in saved["rows"]], saved["transfer"]
    info = HfApi().repo_info(repo["repo_id"], repo_type="dataset", revision=repo["revision"], files_metadata=True)
    output, transfer = [], []
    offsets = collections.Counter()
    for file in info.siblings:
        subset = file.rfilename.split("/")[0]
        if subset not in subsets or not file.rfilename.endswith(".parquet"):
            continue
        url = f"https://huggingface.co/datasets/{repo['repo_id']}/resolve/{repo['revision']}/{file.rfilename}"
        reader = HTTPRangeReader(url, file.size)
        parquet = pq.ParquetFile(reader)
        table = parquet.read(columns=["answer", "context.path"], use_threads=False)
        shard_rows = list(records(table, repo["repo_id"], repo["revision"], subset, file.rfilename, "context", "answer"))
        for row in shard_rows:
            row["global_row_index"] = offsets[subset] + row["row_index"]
        offsets[subset] += len(shard_rows)
        output.extend(shard_rows)
        transfer.append({"file": file.rfilename, "full_shard_bytes": file.size,
                         "fetched_bytes": reader.network_bytes, "range_requests": reader.requests, "rows": len(shard_rows),
                         "sha256": file.lfs.sha256 if file.lfs else None,
                         "verification": "Revision-pinned TLS ranges; text projection, no full-shard digest verification"})
        print(f"TEXT ONLY {file.rfilename}: {reader.network_bytes:,} / {file.size:,} bytes", flush=True)
    save_json(cache, {"schema_version": 2, "repo_id": repo["repo_id"], "revision": repo["revision"],
                      "subsets": requested_subsets, "rows": output, "transfer": transfer})
    return output, transfer


def summarize(rows: list[dict]) -> dict:
    counts = collections.Counter(label for row in rows for label in row["labels"])
    return {"rows": len(rows), "rows_with_source_audio_path": sum(bool(row["source_audio_path"]) for row in rows),
            "unique_texts": len({row["text_sha256"] for row in rows}), "labels": dict(counts),
            "mixed_script_rows": sum(any(label.endswith("mixed_script") for label in row["labels"]) for row in rows),
            "human_verified_rows": sum(row["human_verified"] for row in rows)}


def sasr_group(row: dict) -> str:
    path = row["source_audio_path"]
    if not path:
        raise ValueError("Cannot group SASRBench without source filenames")
    # The stem before `_segN` is a recording proxy, not a proven speaker ID.
    stem = re.sub(r"_seg\d+$", "", Path(path).stem)
    return re.sub(r"-\d+$", "", stem)


def normalized_tokens(text: str):
    return tuple(re.findall(r"[^\W_]+", spoken_text(text).casefold(), flags=re.UNICODE))


def spans(tokens: tuple, size: int = 12):
    return (tokens[offset:offset + size] for offset in range(len(tokens) - size + 1))


def stratum(row: dict):
    for label in ["han_latin_mixed_script", "tamil_latin_mixed_script", "english_malay_lexical_candidate"]:
        if label in row["labels"]:
            return label
    return None


def text_components(unique: dict[str, dict]):
    parent = {key: key for key in unique}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    owners = {}
    for key, row in sorted(unique.items()):
        for span in spans(normalized_tokens(row["text"])):
            if span in owners:
                first, second = find(key), find(owners[span])
                parent[max(first, second)] = min(first, second)
            else:
                owners[span] = key
    return {key: find(key) for key in unique}


def main():
    lock = json.loads((ROOT / "config/assets.lock.json").read_text(encoding="utf-8"))
    meralion = next(repo for repo in lock["repositories"] if repo["repo_id"].startswith("MERaLiON/"))
    sasr = next(repo for repo in lock["repositories"] if repo["repo_id"] == "mjwong/SASRBench-v1")
    train = local_rows(ROOT / meralion["destination"] / "ASR-PART3-Train", meralion, "ASR-PART3-Train", "context", "answer")
    bench = local_rows(ROOT / sasr["destination"] / "data", sasr, "test", "audio", "transcript")
    save_jsonl(PRIVATE / "meralion_part3_downloaded_train.jsonl", train)
    save_jsonl(PRIVATE / "sasrbench_test.jsonl", bench)
    remote, transfer = remote_rows(meralion, ["ASR-PART3-Test", "ASR-PART4-Test"])
    datasets = {"meralion_part3_downloaded_train": train, "sasrbench_test": bench,
                "meralion_part3_test": [row for row in remote if row["subset"] == "ASR-PART3-Test"],
                "meralion_part4_test": [row for row in remote if row["subset"] == "ASR-PART4-Test"]}
    for name, dataset_rows in datasets.items():
        save_jsonl(PRIVATE / f"{name}.jsonl", dataset_rows)
    from build_evaluation_selection import curate_selection
    curate_selection(datasets, transfer, meralion, sasr)


if __name__ == "__main__":
    main()
