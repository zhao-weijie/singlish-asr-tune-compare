import hashlib
import json
import tarfile

import pytest

import daytona_demo as deployment


@pytest.fixture
def staged_root(tmp_path, monkeypatch):
    monkeypatch.setattr(deployment, "ROOT", tmp_path)
    for name in ("api/__init__.py", "api/main.py", "api/compare.py", "pyproject.toml", "uv.lock",
                 ".python-version", "web/dist/index.html", "web/dist/assets/demo.js",
                 "artifacts/models/whisper-tiny/model.safetensors", "config/champion.example.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(deployment, "baseline_files",
                        lambda: [tmp_path / "artifacts/models/whisper-tiny/model.safetensors"])
    return tmp_path


@pytest.fixture
def approved_candidate(staged_root):
    private = staged_root / ".arena-private/experiment"
    private.mkdir(parents=True)
    weights = b"example checkpoint bytes"
    (private / "model.safetensors").write_bytes(weights)
    (private / "config.json").write_text(json.dumps({"model_type": "whisper", "_name_or_path": str(private)}))
    (private / "generation_config.json").write_text("{}")
    (private / "processor_config.json").write_text("{}")
    (private / "tokenizer.json").write_text("{}")
    (private / "tokenizer_config.json").write_text(json.dumps({"name_or_path": str(private)}))
    (private / "training_metrics.json").write_text("PRIVATE")
    (private / "speaker.wav").write_bytes(b"PRIVATE")
    (private / "progress.jsonl").write_text("PRIVATE")
    (private / "pytorch_model.bin").write_bytes(b"PRIVATE")
    config = {"model_id": "fine-tune-001", "label": "Whisper-tiny fine-tune (experimental)",
              "status": "ready", "release_scope": "experimental-comparison",
              "model_revision": hashlib.sha256(weights).hexdigest(), "checkpoint_path": str(private),
              "notes": "PRIVATE", "metrics": {"transcript": "PRIVATE"}}
    config_path = private / "promotion.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path, config, private


def read_config(archive, path):
    with archive.extractfile(path) as stream:
        return json.load(stream)


def test_baseline_bundle_includes_comparison_service_without_candidate(staged_root):
    bundle = staged_root / "bundle.tar"
    assert deployment.prepare(bundle) is None
    with tarfile.open(bundle) as archive:
        names = archive.getnames()
        assert "api/compare.py" in names
        assert "config/candidate.json" not in names
        champion = read_config(archive, "config/champion.json")
        assert champion["model_id"] == deployment.MODEL_ID
        assert champion["status"] == "ready"
        assert champion == read_config(archive, "config/baseline.rollback.json")


def test_candidate_bundle_only_contains_approved_model_files(staged_root, approved_candidate):
    config_path, config, private = approved_candidate
    bundle = staged_root / "bundle.tar"
    candidate = deployment.prepare(bundle, config_path)
    with tarfile.open(bundle) as archive:
        names = archive.getnames()
        expected = {f"{deployment.CANDIDATE_DIR}/{name}" for name in
                    ("model.safetensors", "config.json", "generation_config.json", "processor_config.json",
                     "tokenizer_config.json", "tokenizer.json")}
        assert {name for name in names if name.startswith(deployment.CANDIDATE_DIR)} == expected
        assert read_config(archive, "config/candidate.json") == candidate
        assert candidate == {key: config[key] for key in
                             ("model_id", "label", "status", "release_scope", "model_revision")} | {
                                 "checkpoint_path": deployment.CANDIDATE_DIR}
        assert read_config(archive, f"{deployment.CANDIDATE_DIR}/config.json") == {"model_type": "whisper"}
        assert read_config(archive, f"{deployment.CANDIDATE_DIR}/tokenizer_config.json") == {}
        assert not any(".arena-private" in name for name in names)
        assert not any("PRIVATE" in archive.extractfile(name).read().decode(errors="ignore") for name in expected)
    assert json.loads((private / "config.json").read_text())["_name_or_path"] == str(private)


@pytest.mark.parametrize("change, match", [({"status": "pending"}, "approval"),
                                          ({"release_scope": "development"}, "approval"),
                                          ({"model_revision": "0" * 64}, "do not match"),
                                          ({"model_revision": deployment.BASE_WEIGHTS_SHA256}, "identical"),
                                          ({"model_id": deployment.MODEL_ID}, "own ID")])
def test_invalid_candidate_never_replaces_existing_bundle(staged_root, approved_candidate, change, match):
    config_path, config, _ = approved_candidate
    config_path.write_text(json.dumps(config | change), encoding="utf-8")
    bundle = staged_root / "bundle.tar"
    bundle.write_bytes(b"previous bundle")
    with pytest.raises(ValueError, match=match):
        deployment.prepare(bundle, config_path)
    assert bundle.read_bytes() == b"previous bundle"


def test_old_processor_format_and_missing_tokenizer(approved_candidate):
    config_path, _, checkpoint = approved_candidate
    (checkpoint / "processor_config.json").rename(checkpoint / "preprocessor_config.json")
    deployment.candidate_release(config_path)
    (checkpoint / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="complete"):
        deployment.candidate_release(config_path)


def test_readiness_requires_expected_ids_and_comparison_state():
    health = {"model_ready": True}
    base = {"id": deployment.MODEL_ID, "label": deployment.LABEL}
    expected = {"model_id": "candidate-id", "label": "Experimental candidate"}
    side = {"id": expected["model_id"], "label": expected["label"]}
    deployment.validate_release(health, base, {"ready": False, "baseline": base, "candidate": None}, None)
    deployment.validate_release(health, base, {"ready": True, "baseline": base, "candidate": side}, expected)
    with pytest.raises(RuntimeError, match="comparison"):
        deployment.validate_release(health, base, {"ready": False, "baseline": base, "candidate": None}, expected)
    with pytest.raises(RuntimeError, match="comparison"):
        deployment.validate_release(health, base, {"ready": True, "baseline": base, "candidate": base}, expected)


def test_daytona_sdk_cpu_resources_and_lifecycle_locally():
    from daytona.v2._core import assert_lifecycle_class_support, lifecycle_body

    resources = deployment.sandbox_resources()
    assert resources.cpu == resources.cpu_max == 2
    assert resources.memory_mib == resources.memory_max_mib == 4096
    assert resources.disk_mib == resources.disk_max_mib == 10240
    lifecycle = lifecycle_body(deployment.LIFECYCLE, creating=True)
    assert_lifecycle_class_support(lifecycle, sandbox_class="linux", persistent=False)
    assert lifecycle["on_timeout"] == lifecycle["on_idle_timeout"] == "delete"
