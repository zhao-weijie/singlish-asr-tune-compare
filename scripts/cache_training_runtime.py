"""Cache selected, pinned Linux GPU wheels without installing them on Windows.

Resolve config/pylock.runtime-linux-cu126.toml with uv first. Each downloaded
wheel is checked against the package index's SHA-256 and its ZIP metadata.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import email.parser
import hashlib
import json
from pathlib import Path
import time
import tomllib
import urllib.parse
import urllib.request
import zipfile

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "config/pylock.runtime-linux-cu126.toml"
WHEELS = ROOT / "artifacts/runtime/linux-cp311-cu126/wheels"
REPORT = ROOT / "artifacts/runtime-download-report.json"
TARGET = {**default_environment(), "implementation_name": "cpython", "implementation_version": "3.11.14",
    "os_name": "posix", "platform_machine": "x86_64", "platform_system": "Linux",
    "platform_release": "", "platform_version": "",
    "python_full_version": "3.11.14", "platform_python_implementation": "CPython",
    "python_version": "3.11", "sys_platform": "linux"}


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def choose_wheels() -> list[dict]:
    lock = tomllib.loads(LOCK.read_text(encoding="utf-8"))
    platforms = [f"manylinux_2_{minor}_x86_64" for minor in range(28, 4, -1)]
    platforms.extend(["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"])
    ordered_tags = list(cpython_tags(python_version=(3, 11), abis=["cp311"], platforms=platforms))
    ordered_tags += list(compatible_tags(python_version=(3, 11), interpreter="cp311", platforms=platforms))
    ranks = {tag: index for index, tag in reversed(list(enumerate(ordered_tags)))}
    result = []
    for package in lock["packages"]:
        if package.get("marker"):
            from packaging.markers import Marker
            if not Marker(package["marker"]).evaluate(TARGET):
                continue
        choices = []
        for wheel in package.get("wheels", []):
            name = urllib.parse.unquote(Path(urllib.parse.urlsplit(wheel["url"]).path).name)
            _, _, _, tags = parse_wheel_filename(name)
            common = tags & ranks.keys()
            if common:
                choices.append((min(ranks[tag] for tag in common), name, wheel))
        if not choices:
            raise ValueError(f"No target-compatible wheel: {package['name']}")
        _, filename, wheel = min(choices, key=lambda choice: choice[0])
        size = wheel.get("size")
        if size is None:
            request = urllib.request.Request(wheel["url"], method="HEAD")
            with urllib.request.urlopen(request, timeout=60) as response:
                size = int(response.headers["Content-Length"])
        result.append({"name": package["name"], "version": package["version"],
            "filename": filename, "url": wheel["url"], "bytes": size,
            "sha256": wheel["hashes"]["sha256"],
            "local_path": (WHEELS / filename).relative_to(ROOT).as_posix()})
    return result


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            value.update(block)
    return value.hexdigest()


def download(wheel: dict) -> dict:
    path = ROOT / wheel["local_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == wheel["bytes"] and digest(path) == wheel["sha256"]:
        print(f"CACHED {wheel['filename']}", flush=True)
        return {**wheel, "verified": True, "reused": True}
    partial = path.with_suffix(".whl.part")
    for attempt in range(4):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > wheel["bytes"]:
                offset = 0
            headers = {"User-Agent": "singlish-asr-assets/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(wheel["url"], headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response:
                resumed = offset > 0 and response.status == 206
                with partial.open("ab" if resumed else "wb") as output:
                    while block := response.read(8 * 1024 * 1024):
                        output.write(block)
            if partial.stat().st_size != wheel["bytes"] or digest(partial) != wheel["sha256"]:
                # The known workspace download file is safe to replace on retry.
                partial.unlink(missing_ok=True)
                raise ValueError("Downloaded wheel failed length/hash verification")
            with zipfile.ZipFile(partial) as archive:
                if not any(name.endswith(".dist-info/METADATA") for name in archive.namelist()):
                    raise ValueError("Wheel metadata is missing")
            partial.replace(path)
            print(f"VERIFIED {wheel['filename']} ({wheel['bytes']:,} bytes)", flush=True)
            return {**wheel, "verified": True, "reused": False}
        except Exception as error:
            print(f"RETRY {attempt + 1}/4 {wheel['filename']}: {error}", flush=True)
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def closure(wheels: list[dict]) -> dict:
    metadata = {}
    for wheel in wheels:
        with zipfile.ZipFile(ROOT / wheel["local_path"]) as archive:
            member = next(name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
            value = email.parser.Parser().parsestr(archive.read(member).decode("utf-8"))
        name = canonicalize_name(value["Name"])
        if name != canonicalize_name(wheel["name"]) or Version(value["Version"]) != Version(wheel["version"]):
            raise ValueError(f"Package metadata mismatch: {wheel['filename']}")
        metadata[name] = value
    # Follow base and requested-extra dependencies, using Linux markers rather
    # than the Windows host environment used for acquisition.
    active_extras = {name: set() for name in metadata}
    checked, failures = set(), []
    for name, value in metadata.items():
        requires_python = value.get("Requires-Python")
        if requires_python and not SpecifierSet(requires_python).contains(TARGET["python_full_version"]):
            failures.append(f"{name}: Requires-Python {requires_python} excludes target")
    pending = list(metadata)
    while pending:
        name = pending.pop()
        for raw in metadata[name].get_all("Requires-Dist", []):
            requirement = Requirement(raw)
            contexts = {""} | active_extras[name]
            if requirement.marker and not any(requirement.marker.evaluate({**TARGET, "extra": extra}) for extra in contexts):
                continue
            dependency = canonicalize_name(requirement.name)
            key = (name, raw)
            if key not in checked:
                checked.add(key)
                if dependency not in metadata:
                    failures.append(f"{name}: missing {raw}")
                    continue
                if not requirement.specifier.contains(metadata[dependency]["Version"], prereleases=True):
                    failures.append(f"{name}: {raw} incompatible with {metadata[dependency]['Version']}")
            if dependency in metadata:
                extras = set(requirement.extras) - active_extras[dependency]
                if extras:
                    active_extras[dependency].update(extras)
                    pending.append(dependency)
    return {"passed": not failures, "checked_dependency_requirements": len(checked),
        "failures": failures, "method": "Offline wheel METADATA dependency and target-marker validation; no Linux imports executed on Windows"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    selected_lock = ROOT / "config/runtime-linux-cu126.wheels.lock.json"
    if selected_lock.exists():
        wheels = json.loads(selected_lock.read_text())["wheels"]
    else:
        wheels = choose_wheels()
        save(selected_lock, {"target": TARGET, "wheels": wheels})
    report = {"target": TARGET, "cuda": "12.6", "glibc_minimum": "2.28",
        "recommended_linux_driver_minimum": "560.35.05 (CUDA 12.6 Update 3); verify worker driver and GPU architecture before execution",
        "hardware_note": "CUDA 12.6 targets common pre-Blackwell cloud GPUs; Blackwell workers require a separate CUDA>=12.8 build.",
        "wheels_planned": len(wheels), "bytes_planned": sum(wheel["bytes"] for wheel in wheels),
        "completed": [], "failed": [], "complete": False,
        "exclusions": ["CPU-only duplicate torch", "NeMo", "vLLM", "FlashAttention source builds", "full CUDA Toolkit", "torchvision", "torchaudio"],
        "data_loading": "Use datasets Audio(decode=False) and soundfile/NumPy arrays; TorchCodec and FFmpeg are not included",
        "polyglot_original_checkpoint": {"covered": False,
            "reason": "The original Polyglot-Lion model card uses qwen-asr; qwen-asr==0.0.6 pins transformers==4.57.6 and accelerate==1.12.0, conflicting with this native-Qwen stack",
            "status": "Separate legacy Python environment deferred; reuse the same CUDA/Torch wheel cache if its dependency resolution permits"},
        "sources": ["https://pytorch.org/get-started/previous-versions/",
            "https://pypi.org/pypi/transformers/5.27.1/json", "https://pypi.org/pypi/peft/0.22.0/json",
            "https://huggingface.co/docs/transformers/model_doc/moonshine",
            "https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf",
            "https://docs.nvidia.com/cuda/archive/12.6.3/cuda-toolkit-release-notes/index.html"],
        "validation_scope": "Dependency resolution and offline metadata closure only; target Linux CPU/GPU smoke test is still required"}
    save(REPORT, report)
    print(f"PLAN {len(wheels)} Linux wheels; {report['bytes_planned']:,} bytes", flush=True)
    if args.plan_only:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(download, wheel): wheel for wheel in wheels}
        for future in concurrent.futures.as_completed(tasks):
            try:
                report["completed"].append(future.result())
            except Exception as error:
                report["failed"].append({"filename": tasks[future]["filename"], "error": str(error)})
            save(REPORT, report)
    if not report["failed"]:
        report["dependency_closure"] = closure(wheels)
        report["complete"] = report["dependency_closure"]["passed"]
    report["bytes_verified"] = sum(wheel["bytes"] for wheel in report["completed"])
    save(REPORT, report)
    requirements = ROOT / "config/runtime-linux-cu126.requirements.txt"
    requirements.write_text("# Offline install: uv pip install --no-index --find-links <wheelhouse> --require-hashes -r <this-file>\n" + "\n".join(
        f"{wheel['name']}=={wheel['version']} --hash=sha256:{wheel['sha256']}" for wheel in sorted(wheels, key=lambda item: item['name'])) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("complete", "bytes_planned", "bytes_verified", "failed")}, indent=2), flush=True)
    if not report["complete"]:
        raise SystemExit("Runtime wheelhouse is incomplete; see artifacts/runtime-download-report.json")


if __name__ == "__main__":
    main()
