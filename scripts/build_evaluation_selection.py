"""Build the controller-private 1,000-clip development/blind selection."""
from __future__ import annotations

import collections
import hashlib
import json

from curate_transcripts import ROOT, PRIVATE, classify, normalized_tokens, save_json, save_jsonl, sasr_group, spans, spoken_text, stratum, summarize, text_components


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def curate_selection(datasets: dict, transfer: list, meralion: dict, sasr: dict) -> dict:
    review_path = PRIVATE / "semantic-review.json"
    reviews = json.loads(review_path.read_text(encoding="utf-8"))["decisions_by_global_row_index"] if review_path.exists() else {}
    train, bench, part4 = datasets["meralion_part3_downloaded_train"], datasets["sasrbench_test"], datasets["meralion_part4_test"]
    train_texts = {normalized_tokens(row["text"]) for row in train}
    train_spans = {span for row in train for span in spans(normalized_tokens(row["text"]))}
    bench_texts = {normalized_tokens(row["text"]) for row in bench}
    bench_spans = {span for row in bench for span in spans(normalized_tokens(row["text"]))}
    forbidden_spans = train_spans | bench_spans
    exclusions = collections.Counter()
    unique = {}
    for original in part4:
        row = {**original, **classify(original["text"])}
        review = reviews.get(str(row["global_row_index"]))
        row["semantic_review"] = review
        row["review_status"] = "agent_text_reviewed" if review else "automatic_candidate_not_semantically_reviewed"
        tokens = normalized_tokens(row["text"])
        if tokens in train_texts or tokens in bench_texts:
            exclusions["part4_normalized_transcript_identity_with_train_or_sasr"] += 1
            continue
        if set(spans(tokens)) & forbidden_spans:
            exclusions["part4_12_token_overlap_with_train_or_sasr"] += 1
            continue
        category = stratum(row)
        if not category:
            continue
        if review and review["semantic_label"] != "clear_phrase_or_clause_switch":
            exclusions["part4_borrowing_name_or_uncertain_after_review"] += 1
            continue
        if category != "english_malay_lexical_candidate" and not review:
            native_count = row["han_characters"] or row["tamil_characters"]
            if native_count < (3 if row["han_characters"] else 8) or row["english_anchor_count"] < 2:
                exclusions["part4_weak_script_evidence_awaiting_review"] += 1
                continue
        row["curation_stratum"] = category
        unique.setdefault(digest(" ".join(tokens)), row)
    components = text_components(unique)
    quotas = {"han_latin_mixed_script": 175, "tamil_latin_mixed_script": 50, "english_malay_lexical_candidate": 25}
    counts = {"dev": collections.Counter(), "blind": collections.Counter()}
    selected = {"dev": [], "blind": []}
    reserve = []
    for key, row in sorted(unique.items()):
        group = components[key]
        partition = "dev" if int(digest(f"20261219:{group}")[:8], 16) % 2 == 0 else "blind"
        category = row["curation_stratum"]
        row = {**row, "source_family": "meralion_part4", "curation_partition": partition,
               "text_leakage_group": group, "scoring_text": spoken_text(row["text"]),
               "raw_source_text": row["text"], "raw_source_text_sha256": row["text_sha256"],
               "split_unit": "Normalized transcript/shared-12-token component; speaker/recording provenance unavailable"}
        if counts[partition][category] >= quotas[category]:
            reserve.append(row)
            continue
        selected[partition].append(row)
        counts[partition][category] += 1
    for partition in selected:
        if len(selected[partition]) != 250:
            raise ValueError(f"Insufficient Part4 quota for {partition}: {counts[partition]}")

    control_counts = collections.Counter()
    bench_reserve = []
    bench_seen = set()
    for row in sorted(bench, key=lambda row: digest(f"control20261219:{row['text_sha256']}")):
        tokens = normalized_tokens(row["text"])
        if tokens in train_texts or set(spans(tokens)) & train_spans:
            exclusions["sasr_known_transcript_overlap_with_downloaded_train"] += 1
            continue
        if any(label in row["labels"] for label in ["han_latin_mixed_script", "tamil_latin_mixed_script", "english_malay_lexical_candidate"]):
            exclusions["sasr_mixed_script_or_malay_candidates_excluded_from_controls"] += 1
            continue
        token_key = digest(" ".join(tokens))
        if token_key in bench_seen:
            exclusions["sasr_duplicate_normalized_transcript"] += 1
            continue
        bench_seen.add(token_key)
        group = sasr_group(row)
        partition = "dev" if int(digest(f"sasr-conversation-20261219:{group}")[:8], 16) % 2 == 0 else "blind"
        row = {**row, "source_family": "sasrbench", "curation_partition": partition,
               "curation_stratum": "english_dominant_vernacular_control", "inferred_conversation_family": group,
               "raw_source_text": row["text"], "raw_source_text_sha256": row["text_sha256"],
               "scoring_text": row["text"], "review_status": "lexically_screened_control_not_guaranteed_monolingual",
               "split_unit": "Filename conversation-family prefix across channels; inferred, not confirmed speaker identity"}
        if control_counts[partition] >= 250:
            bench_reserve.append(row)
            continue
        selected[partition].append(row)
        control_counts[partition] += 1
    if control_counts != {"dev": 250, "blind": 250}:
        raise ValueError(f"Insufficient SASR control pool: {control_counts}")
    unresolved = []
    for partition, rows in selected.items():
        assert len(rows) == 500
        for row in rows:
            if row["source_family"] != "meralion_part4":
                continue
            category = row["curation_stratum"]
            native_count = row["han_characters"] or row["tamil_characters"]
            needs_review = category == "english_malay_lexical_candidate" or native_count < 6 or row["english_anchor_count"] < 2
            if needs_review and not row["semantic_review"]:
                unresolved.append({"global_row_index": row["global_row_index"], "partition": partition, "stratum": category})
    for partition, rows in selected.items():
        rows.sort(key=lambda row: (row["source_family"], row["global_row_index"]))
        save_jsonl(PRIVATE / f"evaluation-{partition}.jsonl", rows)
    save_jsonl(PRIVATE / "evaluation-reserve.jsonl", reserve + bench_reserve)
    save_json(PRIVATE / "semantic-review-pending.json", unresolved)
    groups = {partition: {row["inferred_conversation_family"] for row in rows if row["source_family"] == "sasrbench"} for partition, rows in selected.items()}
    assert not groups["dev"] & groups["blind"]
    text_groups = {partition: {row["text_leakage_group"] for row in rows if row["source_family"] == "meralion_part4"} for partition, rows in selected.items()}
    assert not text_groups["dev"] & text_groups["blind"]
    counts_all = {partition: dict(collections.Counter(row["curation_stratum"] for row in rows)) for partition, rows in selected.items()}
    reviewed_counts = {partition: sum(bool(row.get("semantic_review")) for row in rows) for partition, rows in selected.items()}
    metadata_cache = PRIVATE / "remote-text-index.json"
    acquisition_passes = json.loads(metadata_cache.read_text(encoding="utf-8")).get("acquisition_passes", 1)
    report = {"schema_version": 2, "scope": "Transcript-only curation, no additional audio downloaded or decoded",
        "revisions": {meralion["repo_id"]: meralion["revision"], sasr["repo_id"]: sasr["revision"]},
        "datasets": {name: summarize(rows) for name, rows in datasets.items()},
        "remote_transfer": {"fetched_bytes": sum(item["fetched_bytes"] for item in transfer),
            "full_shard_bytes": sum(item["full_shard_bytes"] for item in transfer), "files": transfer,
            "observed_metadata_passes": acquisition_passes,
            "observed_total_metadata_bytes": acquisition_passes * sum(item["fetched_bytes"] for item in transfer),
            "note": "Byte counts cover HTTP range payloads for transcript/path projection only; Hub API metadata response payloads are excluded."},
        "selection": {"total_rows": 1000, "dev_rows": 500, "blind_rows": 500,
            "source_counts": {"sasrbench": 500, "meralion_part4": 500}, "strata_by_partition": counts_all,
            "agent_semantically_reviewed_selected_by_partition": reviewed_counts,
            "selected_malay_rows": 50, "pending_required_semantic_reviews": len(unresolved),
            "speaker_disjoint_verified": False, "recording_disjoint_verified": False,
            "sasr_conversation_family_groups": {key: len(value) for key, value in groups.items()},
            "sasr_conversation_family_overlap": 0, "part4_text_component_overlap": 0,
            "source_ids_frozen": not unresolved, "audio_download_approved": not unresolved,
            "dev_manifest": ".arena-private/curation/evaluation-dev.jsonl",
            "blind_manifest": ".arena-private/curation/evaluation-blind.jsonl",
            "reserve_rows": len(reserve) + len(bench_reserve)},
        "exclusions": dict(exclusions),
        "label_notes": [
            "Speaker turn markup is removed before script and language-evidence classification and is separately supplied as scoring_text.",
            "Han+Latin and Tamil+Latin are direct script evidence; they are not automatically confirmed language pairs or phrase switches.",
            "All selected Malay lexical candidates and weak selected script cases require agent semantic text review; human/audio review remains undone.",
            "SASR controls are English-dominant/vernacular and lexically screened, not guaranteed monolingual. Native Latin-script switching can escape a small lexicon.",
            "Part4 lacks speaker/recording provenance; text component separation does not establish speaker/recording separation.",
            "SASR filename prefix groups channels conservatively, e.g.3040-1/3040-2 ->3040. This is an inferred conversation family, not a speaker ID.",
            "User approved selected SASR development controls. The full SASR benchmark cannot subsequently be called untouched blind; unused rows remain reserve.",
            "No blind transcripts or per-example results are published in aggregate reports; all selection text stays under .arena-private.",
        ]}
    save_json(ROOT / "artifacts/transcript-curation-report.json", report)
    selection_lock = {"schema_version": 1, "source_ids_frozen": not unresolved, "selection": report["selection"],
        "manifests": {partition: {"path": f".arena-private/curation/evaluation-{partition}.jsonl", "sha256": hashlib.sha256((PRIVATE/f'evaluation-{partition}.jsonl').read_bytes()).hexdigest()} for partition in selected}}
    save_json(PRIVATE / "evaluation-selection.lock.json", selection_lock)
    print(json.dumps({"datasets": report["datasets"], "selection": report["selection"], "exclusions": report["exclusions"]}, indent=2), flush=True)
    return report
