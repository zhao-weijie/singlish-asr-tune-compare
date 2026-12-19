import hashlib
import json

import pytest

import evaluate_asr as evaluation


def test_scoring_normalizes_mixed_script_and_punctuation():
    assert evaluation.tokenize("Cafe\u0301, ＡBC你好! தமிழ் — LAH?") == [
        "café", "ａbc", "你", "好", "தமிழ்", "lah"
    ]
    assert evaluation.tokenize("Straße can't") == ["strasse", "can", "t"]
    assert evaluation.edit_distance(["你", "好"], ["你", "啊", "好"]) == 1
    assert evaluation.edit_distance(["hello", "lah"], []) == 2
    assert evaluation.edit_distance(["hello"], ["halo"]) == 1


def test_select_rows_is_deterministic_and_respects_quota():
    rows = []
    for category, quota in evaluation.QUOTAS.items():
        for index in range(quota * 2):
            rows.append({"repo_id": category, "revision": "test", "subset": "test",
                         "global_row_index": index, "curation_stratum": category})
    selected = evaluation.select_rows(rows, "dev")
    assert selected == evaluation.select_rows(list(reversed(rows)), "dev")
    assert evaluation.Counter(row["curation_stratum"] for row in selected) == evaluation.QUOTAS


def scored(control_edits, other_edits):
    rows = []
    for category, quota in evaluation.QUOTAS.items():
        edits = control_edits if category == evaluation.CONTROL else other_edits
        for index in range(quota):
            rows.append({"id": f"{category}:{index}", "stratum": category,
                         "reference_tokens": 5, "edits": edits})
    return {"clips": rows, "scores": evaluation.summarize_scores(rows)}


def test_gate_requires_strict_overall_and_no_control_increase():
    baseline = scored(2, 3)
    assert evaluation.qualifies(baseline, scored(2, 2))
    assert not evaluation.qualifies(baseline, scored(3, 0))
    assert not evaluation.qualifies(baseline, scored(2, 3))
    incomplete = scored(1, 1)
    incomplete["clips"].pop()
    incomplete["scores"] = evaluation.summarize_scores(incomplete["clips"])
    with pytest.raises(evaluation.EvaluationError, match="Unpaired"):
        evaluation.qualifies(baseline, incomplete)


def test_cross_split_pcm_overlap_blocks_evaluation():
    row = {"repo_id": "example", "revision": "rev", "subset": "test", "global_row_index": 1,
           "pcm_sha256": "same"}
    with pytest.raises(evaluation.EvaluationError, match="pcm_sha256"):
        evaluation.verify_disjoint([row], [{**row, "global_row_index": 2}])


def test_blind_reservation_cannot_be_overwritten(tmp_path):
    path = tmp_path / "blind.started.json"
    evaluation.write_new(path, {"nominee": 1})
    with pytest.raises(FileExistsError):
        evaluation.write_new(path, {"nominee": 2})
    assert evaluation.read_json(path) == {"nominee": 1}


@pytest.mark.parametrize("processor_config", ["preprocessor_config.json", "processor_config.json"])
def test_checkpoint_accepts_legacy_and_current_processor_config(tmp_path, processor_config):
    for name in ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json", processor_config):
        (tmp_path / name).write_text("fixture", encoding="utf-8")
    configuration = {"checkpoint_path": str(tmp_path), "model_id": "fixture", "model_revision": "abc"}
    assert processor_config in evaluation.checkpoint_identity(configuration)["files_sha256"]
    (tmp_path / processor_config).unlink()
    with pytest.raises(evaluation.EvaluationError, match="Incomplete reloadable checkpoint"):
        evaluation.checkpoint_identity(configuration)


def test_decoder_settings_allow_serialization_metadata_only():
    baseline = {"transformers_version": "4.31.0.dev0", "_from_model_config": True,
                "task": "transcribe", "language": None, "suppress_tokens": [1, 2]}
    exported = {**baseline, "transformers_version": "5.27.1", "_from_model_config": False}
    assert evaluation.decoder_settings(baseline) == evaluation.decoder_settings(exported)
    assert evaluation.decoder_settings(baseline) != evaluation.decoder_settings({**exported, "language": "en"})


def test_baseline_identity_uses_committed_asset_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    checkpoint = tmp_path / evaluation.BASELINE["checkpoint_path"]
    checkpoint.mkdir(parents=True)
    records = []
    for name in ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "processor_config.json"):
        data = name.encode()
        (checkpoint / name).write_bytes(data)
        records.append({"path": name, "sha256": hashlib.sha256(data).hexdigest(), "git_blob_sha1": None})
    # Also exercise the Git blob digest used for small upstream files.
    records[-1]["sha256"] = None
    data = (checkpoint / records[-1]["path"]).read_bytes()
    records[-1]["git_blob_sha1"] = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    (tmp_path / "config").mkdir()
    (tmp_path / "config/assets.lock.json").write_text(json.dumps({"repositories": [{
        "repo_id": "openai/whisper-tiny", "revision": evaluation.BASELINE["model_revision"], "files": records,
    }]}), encoding="utf-8")
    assert evaluation.checkpoint_identity(evaluation.BASELINE)["model_id"] == evaluation.BASELINE["model_id"]
    (checkpoint / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(evaluation.EvaluationError, match="differs from pinned"):
        evaluation.checkpoint_identity(evaluation.BASELINE)
