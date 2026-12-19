"""Independent controller-only validation; reports counts, never transcripts."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".arena-private/curation"


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def identity(row: dict) -> tuple:
    return tuple(row[key] for key in ("repo_id", "revision", "source_shard", "row_index"))


def normalized(text: str) -> tuple:
    stripped = re.sub(r"<Speaker\d+>\s*:", " ", text, flags=re.IGNORECASE)
    return tuple(re.findall(r"[^\W_]+", stripped.casefold(), flags=re.UNICODE))


def spans(tokens: tuple, width: int = 12) -> set[tuple]:
    return {tokens[start:start + width] for start in range(len(tokens) - width + 1)}


def family(row: dict) -> str:
    path = row.get("source_audio_path")
    if not path:
        raise ValueError("Missing SASR provenance path")
    return re.sub(r"-\d+$", "", re.sub(r"_seg\d+$", "", Path(path).stem))


def main() -> None:
    files = {name: PRIVATE / f"evaluation-{name}.jsonl" for name in ("dev", "blind")}
    buffers = {name: path.read_bytes() for name, path in files.items()}
    manifests = {name: [json.loads(line) for line in value.decode("utf-8").splitlines() if line.strip()]
                 for name, value in buffers.items()}
    lock = json.loads((PRIVATE / "evaluation-selection.lock.json").read_text(encoding="utf-8"))
    benchmark, part4 = load(PRIVATE / "sasrbench_test.jsonl"), load(PRIVATE / "meralion_part4_test.jsonl")
    train = load(PRIVATE / "meralion_part3_downloaded_train.jsonl")
    sources = benchmark + part4
    source_lookup = {identity(row): row for row in sources}
    failures, checks = [], {}

    def check(name: str, passed: bool, **counts) -> None:
        checks[name] = {"passed": bool(passed), **counts}
        if not passed:
            failures.append(name)

    check("partition_sizes", all(len(rows) == 500 for rows in manifests.values()),
          counts={name: len(rows) for name, rows in manifests.items()})
    family_counts = {name: dict(Counter(row["source_family"] for row in rows)) for name, rows in manifests.items()}
    check("source_balance", all(counts == {"sasrbench": 250, "meralion_part4": 250}
          for counts in family_counts.values()), counts=family_counts)
    expected_strata = {"english_dominant_vernacular_control": 250, "han_latin_mixed_script": 175,
        "tamil_latin_mixed_script": 50, "english_malay_lexical_candidate": 25}
    strata_counts = {name: dict(Counter(row["curation_stratum"] for row in rows)) for name, rows in manifests.items()}
    check("strata_quotas", all(counts == expected_strata for counts in strata_counts.values()), counts=strata_counts)
    all_selected = manifests["dev"] + manifests["blind"]
    selected_ids = {name: {identity(row) for row in rows} for name, rows in manifests.items()}
    identity_overlap = len(selected_ids["dev"] & selected_ids["blind"])
    duplicate_rows = len(all_selected) - len({identity(row) for row in all_selected})
    check("unique_source_rows", duplicate_rows == 0 and identity_overlap == 0,
          duplicate_rows=duplicate_rows, cross_partition_identity_overlap=identity_overlap)
    wrong_sources = sum(identity(row) not in source_lookup for row in all_selected)
    wrong_text = sum(row["text"] != source_lookup[identity(row)]["text"]
                     for row in all_selected if identity(row) in source_lookup)
    wrong_text_hash = sum(row.get("text_sha256") != hashlib.sha256(row["text"].encode()).hexdigest()
                          for row in all_selected)
    check("source_identity_and_text_integrity", wrong_sources + wrong_text + wrong_text_hash == 0,
          missing_source_rows=wrong_sources, changed_texts=wrong_text, wrong_text_hashes=wrong_text_hash)
    remaining_markup = sum(bool(re.search(r"<Speaker\d+>\s*:", row.get("scoring_text", ""), re.IGNORECASE)) for row in all_selected)
    scoring_changes = sum(normalized(row.get("scoring_text", "")) != normalized(row["text"]) for row in all_selected)
    check("scoring_text_preserves_words_without_speaker_markup", remaining_markup + scoring_changes == 0,
          scoring_rows_with_speaker_markup=remaining_markup, scoring_rows_with_changed_normalized_words=scoring_changes)
    token_sets = {name: {normalized(row["text"]) for row in rows} for name, rows in manifests.items()}
    gram_sets = {name: {span for row in rows for span in spans(normalized(row["text"]))}
                 for name, rows in manifests.items()}
    shared_text = len(token_sets["dev"] & token_sets["blind"])
    shared_spans = len(gram_sets["dev"] & gram_sets["blind"])
    check("direct_normalized_text_separation", shared_text == 0, shared_normalized_transcripts=shared_text)
    check("direct_12_token_span_separation", shared_spans == 0, shared_12_token_spans=shared_spans)

    # Test transitive connections through the full source universe, not just
    # duplicate edges between selected examples. This can detect reserve bridges.
    parents = list(range(len(sources)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first, second):
        left, right = find(first), find(second)
        if left != right:
            parents[max(left, right)] = min(left, right)

    text_owner, span_owner = {}, {}
    id_to_index = {}
    for index, row in enumerate(sources):
        id_to_index[identity(row)] = index
        tokens = normalized(row["text"])
        if tokens in text_owner:
            union(index, text_owner[tokens])
        else:
            text_owner[tokens] = index
        for gram in spans(tokens):
            if gram in span_owner:
                union(index, span_owner[gram])
            else:
                span_owner[gram] = index
    roots = {name: {find(id_to_index[key]) for key in ids if key in id_to_index}
             for name, ids in selected_ids.items()}
    shared_components = len(roots["dev"] & roots["blind"])
    check("full_source_text_component_separation", shared_components == 0,
          shared_components=shared_components, source_universe_rows=len(sources))

    sasr_families = {name: {family(row) for row in rows if row["source_family"] == "sasrbench"}
                     for name, rows in manifests.items()}
    shared_families = len(sasr_families["dev"] & sasr_families["blind"])
    check("sasr_conversation_family_separation", shared_families == 0,
          inferred_family_counts={name: len(groups) for name, groups in sasr_families.items()},
          overlapping_inferred_families=shared_families)
    train_text = {normalized(row["text"]) for row in train}
    train_grams = {gram for tokens in train_text for gram in spans(tokens)}
    training_matches = {name: {"normalized_transcript_rows": sum(normalized(row["text"]) in train_text for row in rows),
        "shared_12_token_rows": sum(bool(spans(normalized(row["text"])) & train_grams) for row in rows)}
        for name, rows in manifests.items()}
    check("known_training_text_overlap_exclusions", not any(sum(counts.values()) for counts in training_matches.values()),
          downloaded_training_rows=len(train), matches=training_matches)

    manifest_hashes = {name: hashlib.sha256(value).hexdigest() for name, value in buffers.items()}
    lock_hash_matches = all(lock["manifests"][name]["sha256"] == value for name, value in manifest_hashes.items())
    unchanged = all(path.read_bytes() == buffers[name] for name, path in files.items())
    check("manifest_lock_and_stability", lock_hash_matches and unchanged,
          lock_hash_matches=lock_hash_matches, manifests_unchanged_during_validation=unchanged)
    frozen = lock.get("source_ids_frozen") is True and lock.get("selection", {}).get("source_ids_frozen") is True
    check("selection_frozen", frozen, frozen=frozen)
    review_counts = {"selected_part4_rows": sum(row["source_family"] == "meralion_part4" for row in all_selected),
        "agent_semantically_reviewed_part4_rows": sum(row["source_family"] == "meralion_part4" and bool(row.get("semantic_review")) for row in all_selected),
        "human_verified_rows": sum(bool(row.get("human_verified")) for row in all_selected)}
    report = {"schema_version": 1, "complete": not failures, "counts_only": True,
        "status": "passed" if not failures else "pending_freeze" if failures == ["selection_frozen"] else "failed",
        "checks": checks, "failures": failures, "manifest_sha256": manifest_hashes,
        "semantic_review_coverage": review_counts,
        "normalization": "Remove <SpeakerN>: tags; casefold; Unicode alphanumeric token runs excluding underscore; shared 12-token spans",
        "limitations": ["Speaker separation cannot be verified: original MERaLiON speaker/recording provenance is absent.",
            "SASR conversation family is an inferred filename grouping, not confirmed speaker identity.",
            "Text separation does not establish acoustic recording separation or rule out resegmented/shared recordings.",
            "Training overlap checks cover 1,688 downloaded training rows, not the complete 83.6 GB training corpus.",
            "Strong mixed-script cases without semantic review remain language-switch candidates; text-only review is not human/audio verification.",
            "No blind transcripts or per-example experiment errors are disclosed by this validator; no new downloads or GPU execution occurred."]}
    destination = ROOT / "artifacts/curation-validation.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
