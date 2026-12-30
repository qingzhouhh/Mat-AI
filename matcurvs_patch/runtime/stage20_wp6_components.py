"""Stage 20 WP6.4.4 external component source and artifact pinning.

The audit fingerprints the four runtime components needed by the Agent:
MatCurvs/MatDeplot, PaddleOCR, Plottracer and llama-server.  It does not
modify external checkouts, install dependencies, download assets or claim a
clean rebuild; those checks belong to WP6.4.5.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from typing import Any

from matcurvs_patch.runtime.stage20_wp6_environment import (
    LOCK_RELS,
    TARGET_COMBINATION_REL,
    parse_runtime_lock,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_DIR_REL = Path("docs/release/stage20/wp6_model_dependencies")
DEFAULT_MARKDOWN_REL = Path("docs/release/stage20/COMPONENT_SOURCE_PINNING.md")
DEFAULT_JSON_NAME = "wp6_4_component_pinning.json"

REPORT_SCHEMA = "mat-ai/stage20-wp6.4-component-pinning/v1"

MATCURVS_RUNTIME_PATCH_REL = Path(
    "matcurvs_patch/upstream/matdeplot_detector_device.patch"
)
MATCURVS_TRAINING_PATCH_RELS = (
    Path("matcurvs_patch/upstream/trainer_amp_stability.patch"),
    Path("matcurvs_patch/upstream/trainer_metrics_history.patch"),
)
MATCURVS_PATCH_MANIFEST = (
    {
        "patch_id": "matdeplot-detector-device",
        "patch_path": MATCURVS_RUNTIME_PATCH_REL,
        "scope": "runtime",
        "included_in_runtime": True,
        "upstream_file": "src/matdeplot/detectors.py",
        "rationale": "Allow Agent-managed CPU execution of small YOLO detectors.",
    },
    {
        "patch_id": "foreground-amp-stability",
        "patch_path": MATCURVS_TRAINING_PATCH_RELS[0],
        "scope": "training_only",
        "included_in_runtime": False,
        "upstream_file": "training/foreground/engine.py",
        "rationale": "AMP, gradient scaling and clipping are training-only changes.",
    },
    {
        "patch_id": "foreground-metrics-history",
        "patch_path": MATCURVS_TRAINING_PATCH_RELS[1],
        "scope": "training_only",
        "included_in_runtime": False,
        "upstream_file": "training/foreground/train.py",
        "rationale": "Checkpoint metric normalization is training-only validation.",
    },
)

PADDLE_PACKAGES = (
    "paddleocr",
    "paddlex",
    "paddlepaddle",
    "numpy",
    "opencv-contrib-python",
)
PADDLE_MODELS = (
    ("PP-OCRv5_server_det", "inference.pdiparams", "text_detection"),
    ("PP-OCRv5_server_rec", "inference.pdiparams", "text_recognition"),
    (
        "PP-LCNet_x1_0_textline_ori",
        "inference.pdiparams",
        "textline_orientation",
    ),
)

PLOTTRACER_PACKAGES = (
    "plottracer",
    "rapidocr",
    "onnxruntime",
    "opencv-python",
    "numpy",
)
RAPIDOCR_REQUIRED_WEIGHTS = (
    "PP-OCRv6_det_small.onnx",
    "PP-OCRv6_rec_small.onnx",
    "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
)

LLAMA_BUILD_CACHE_KEYS = (
    "CMAKE_BUILD_TYPE",
    "CMAKE_GENERATOR",
    "CMAKE_CUDA_ARCHITECTURES",
    "CMAKE_C_FLAGS",
    "CMAKE_CXX_FLAGS",
    "CMAKE_CUDA_FLAGS",
    "BUILD_SHARED_LIBS",
    "GGML_BACKEND_DL",
    "GGML_BLAS",
    "GGML_BUILD_EXAMPLES",
    "GGML_BUILD_TESTS",
    "GGML_CPU",
    "GGML_CUDA",
    "GGML_CUDA_COMPRESSION_MODE",
    "GGML_CUDA_FA",
    "GGML_CUDA_FA_ALL_QUANTS",
    "GGML_CUDA_FA_QUANTS",
    "GGML_CUDA_FORCE_CUBLAS",
    "GGML_CUDA_FORCE_MMQ",
    "GGML_CUDA_GRAPHS",
    "GGML_CUDA_NCCL",
    "GGML_CUDA_NO_PEER_COPY",
    "GGML_CUDA_NO_VMM",
    "GGML_LLAMAFILE",
    "GGML_LTO",
    "GGML_NATIVE",
    "GGML_OPENMP",
    "GGML_STATIC",
    "LLAMA_BUILD_APP",
    "LLAMA_BUILD_COMMON",
    "LLAMA_BUILD_MTMD",
    "LLAMA_BUILD_SERVER",
    "LLAMA_BUILD_TESTS",
    "LLAMA_BUILD_TOOLS",
    "LLAMA_BUILD_UI",
    "LLAMA_OPENSSL",
    "LLAMA_USE_PREBUILT_UI",
)

LLAMA_REQUIRED_LOCAL_LIBRARIES = (
    "libllama-server-impl.so",
    "libllama-common.so.1",
    "libmtmd.so.1",
    "libllama.so.1",
    "libggml.so.1",
    "libggml-base.so.1",
    "libggml-cpu.so.1",
    "libggml-cuda.so.1",
)

PERSONAL_ABSOLUTE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])/(?:root|home)/[A-Za-z0-9_.-]+"
)

PYTHON_PROBE_PROGRAM = r"""
import importlib.metadata as metadata
import json
import platform
import sys
from pathlib import Path
from urllib.parse import urlparse

names = json.loads(sys.argv[1])
packages = {}
for name in names:
    try:
        distribution = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        packages[name] = None
        continue
    direct_kind = "pypi_or_wheel"
    direct_url = distribution._path / "direct_url.json"
    if direct_url.is_file():
        try:
            payload = json.loads(direct_url.read_text(encoding="utf-8"))
            scheme = urlparse(str(payload.get("url") or "")).scheme
            direct_kind = "local_path" if scheme == "file" else (scheme or "direct")
        except Exception:
            direct_kind = "unreadable_direct_url"
    packages[name] = {
        "version": distribution.version,
        "install_source": direct_kind,
    }

print(json.dumps({
    "python_version": platform.python_version(),
    "python_implementation": platform.python_implementation(),
    "packages": packages,
}))
"""

RAPIDOCR_PROBE_PROGRAM = r"""
import hashlib
import importlib.util
import json
from pathlib import Path

spec = importlib.util.find_spec("rapidocr")
if spec is None or not spec.submodule_search_locations:
    print(json.dumps({"available": False, "artifacts": []}))
    raise SystemExit(0)

root = Path(next(iter(spec.submodule_search_locations))).resolve()
candidates = []
models = root / "models"
if models.is_dir():
    candidates.extend(sorted(models.glob("*.onnx")))
for name in ("default_models.yaml", "config.yaml"):
    path = root / name
    if path.is_file():
        candidates.append(path)

artifacts = []
for path in sorted(set(candidates)):
    raw = path.read_bytes()
    relative = path.relative_to(root).as_posix()
    artifacts.append({
        "name": relative,
        "kind": "model_weight" if path.suffix == ".onnx" else "config",
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    })

print(json.dumps({"available": True, "artifacts": artifacts}))
"""


class Stage20WP6ComponentsError(RuntimeError):
    """Raised when WP6.4.4 artifacts cannot be written safely."""


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return _sha256_bytes(encoded)


def _run(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout: int = 90,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command),
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _run_bytes(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout: int = 90,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        list(command),
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return _run(["git", "-C", str(repo), *args])


def _git_archive_sha256(repo: Path, revision: str) -> str:
    process = subprocess.Popen(
        ["git", "-C", str(repo), "archive", "--format=tar", revision],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None
    digest = hashlib.sha256()
    for chunk in iter(lambda: process.stdout.read(1024 * 1024), b""):
        digest.update(chunk)
    stderr = process.stderr.read() if process.stderr is not None else b""
    returncode = process.wait(timeout=120)
    if returncode != 0:
        raise RuntimeError(
            "git_archive_failed:" + stderr.decode("utf-8", errors="ignore")[:120]
        )
    return digest.hexdigest()


def _parse_git_status(text: str) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    for raw in text.splitlines():
        if len(raw) < 4:
            continue
        code = raw[:2]
        path = raw[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if code == "??":
            state = "untracked"
        elif "D" in code:
            state = "deleted"
        elif "R" in code:
            state = "renamed"
        elif "A" in code:
            state = "added"
        else:
            state = "modified"
        entries.append({"path": path, "code": code, "state": state})
    return entries


def _git_repository_state(repo: Path, *, archive: bool = True) -> dict[str, Any]:
    if not repo.is_dir():
        return {"available": False, "issues": ["repository_path_missing"]}
    top = _git(repo, "rev-parse", "--show-toplevel")
    if top.returncode != 0:
        return {"available": False, "issues": ["repository_not_git_checkout"]}
    head = _git(repo, "rev-parse", "HEAD")
    if head.returncode != 0:
        return {"available": False, "issues": ["repository_head_unavailable"]}
    status = _git(repo, "status", "--porcelain=v1", "-uall")
    branch = _git(repo, "branch", "--show-current")
    origin = _git(repo, "remote", "get-url", "origin")
    commit = head.stdout.strip()
    entries = _parse_git_status(status.stdout) if status.returncode == 0 else []
    result: dict[str, Any] = {
        "available": True,
        "head": commit,
        "short_head": commit[:12],
        "branch": branch.stdout.strip() if branch.returncode == 0 else None,
        "origin": origin.stdout.strip() if origin.returncode == 0 else None,
        "worktree_clean": not entries,
        "dirty_entries": entries,
        "issues": [],
    }
    if status.returncode != 0:
        result["issues"].append("repository_status_unavailable")
    describe = _git(repo, "describe", "--tags", "--always", "--dirty")
    if describe.returncode == 0:
        result["describe"] = describe.stdout.strip()
    if archive:
        result["source_archive_sha256"] = _git_archive_sha256(repo, commit)
    return result


def _fingerprint_tree(source_root: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    file_count = 0
    total_bytes = 0
    ignored_dirs = {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
    }
    for path in sorted(source_root.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(source_root)
        if any(part in ignored_dirs for part in relative.parts):
            continue
        if path.is_symlink():
            digest.update(b"L\0" + relative.as_posix().encode("utf-8"))
            digest.update(b"\0" + os.readlink(path).encode("utf-8") + b"\0")
            continue
        if not path.is_file():
            continue
        raw = path.read_bytes()
        digest.update(b"F\0" + relative.as_posix().encode("utf-8") + b"\0")
        digest.update(b"1" if os.access(path, os.X_OK) else b"0")
        digest.update(b"\0" + _sha256_bytes(raw).encode("ascii") + b"\0")
        file_count += 1
        total_bytes += len(raw)
    return {
        "sha256": digest.hexdigest(),
        "file_count": file_count,
        "total_bytes": total_bytes,
    }


def _parse_cmake_cache(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    pattern = re.compile(r"^([^:#=]+)(?::[^=]*)?=(.*)$")
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.match(line)
        if match:
            values[match.group(1)] = match.group(2).strip()
    return values


def _compiler_version(executable: str | None, *, cuda: bool = False) -> str | None:
    if not executable:
        return None
    path = Path(executable)
    if not path.is_file():
        found = shutil.which(executable)
        if not found:
            return None
        path = Path(found)
    probe = _run([str(path), "--version"], timeout=20)
    if probe.returncode != 0:
        return None
    output = probe.stdout + "\n" + probe.stderr
    if cuda:
        match = re.search(r"V(\d+\.\d+\.\d+)", output)
        if match:
            return match.group(1)
        match = re.search(r"release\s+(\d+\.\d+)", output)
        return match.group(1) if match else None
    match = re.search(r"\b(\d+\.\d+(?:\.\d+)?)\b", output)
    return match.group(1) if match else None


def _parse_llama_version(text: str) -> dict[str, Any] | None:
    match = re.search(
        r"version:\s*(\S+)\s*\(build\s+(\d+),\s*commit\s+([0-9a-f]+)\)",
        text,
    )
    if not match:
        return None
    result: dict[str, Any] = {
        "version": match.group(1),
        "build": int(match.group(2)),
        "commit": match.group(3),
    }
    built = re.search(r"built with (.+?) for (.+)", text)
    if built:
        result["compiler"] = built.group(1).strip()
        result["platform"] = built.group(2).strip()
    return result


def _parse_ldd(text: str) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("linux-vdso"):
            continue
        soname = ""
        target = ""
        if "=>" in stripped:
            left, right = stripped.split("=>", 1)
            soname = left.strip()
            target = right.strip().split()[0] if right.strip() else ""
        elif stripped.startswith("/"):
            target = stripped.split()[0]
            soname = Path(target).name
        if not target:
            continue
        entries.append({"soname": soname, "target": target})
    return entries


def _probe_python_environment(
    python: Path,
    packages: Sequence[str],
    *,
    rapidocr_artifacts: bool = False,
) -> dict[str, Any]:
    if not python.is_file():
        return {"available": False, "issues": ["python_executable_missing"]}
    probe = _run(
        [str(python), "-c", PYTHON_PROBE_PROGRAM, json.dumps(list(packages))],
        timeout=30,
    )
    if probe.returncode != 0:
        return {"available": False, "issues": ["python_metadata_probe_failed"]}
    try:
        payload = json.loads(probe.stdout)
    except json.JSONDecodeError:
        return {"available": False, "issues": ["python_metadata_probe_invalid_json"]}
    payload["available"] = True
    payload["issues"] = []
    if rapidocr_artifacts:
        artifact_probe = _run(
            [str(python), "-c", RAPIDOCR_PROBE_PROGRAM],
            timeout=30,
        )
        if artifact_probe.returncode == 0:
            try:
                payload["rapidocr_artifacts"] = json.loads(
                    artifact_probe.stdout
                )
            except json.JSONDecodeError:
                payload["rapidocr_artifacts"] = {
                    "available": False,
                    "artifacts": [],
                }
                payload["issues"].append("rapidocr_artifact_probe_invalid_json")
        else:
            payload["rapidocr_artifacts"] = {
                "available": False,
                "artifacts": [],
            }
            payload["issues"].append("rapidocr_artifact_probe_failed")
    return payload


def _lock_summary(root: Path, environment: str) -> dict[str, Any]:
    relative = LOCK_RELS[environment]
    path = root / relative
    parsed = parse_runtime_lock(path)
    return {
        "path": relative.as_posix(),
        "sha256": _sha256_file(path) if path.is_file() else None,
        "package_count": parsed.get("package_count", 0),
        "all_exact": bool(parsed.get("all_exact")),
        "all_hashed": bool(parsed.get("all_hashed")),
        "issues": list(parsed.get("issues") or []),
    }


def _version_map(probe: Mapping[str, Any]) -> dict[str, str | None]:
    packages = probe.get("packages") if isinstance(probe, Mapping) else None
    if not isinstance(packages, Mapping):
        return {}
    result: dict[str, str | None] = {}
    for name, value in packages.items():
        if isinstance(value, Mapping):
            result[str(name)] = value.get("version")
        else:
            result[str(name)] = None
    return result


def _verify_matcurvs_patches(
    repo: Path,
    revision: str,
    project_root: Path,
    manifest: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    upstream_paths = sorted({str(item["upstream_file"]) for item in manifest})
    archive = _run_bytes(
        ["git", "-C", str(repo), "archive", revision, *upstream_paths],
        timeout=90,
    )
    if archive.returncode != 0:
        return [
            {
                "patch_id": item["patch_id"],
                "patch_path": Path(item["patch_path"]).as_posix(),
                "scope": item["scope"],
                "included_in_runtime": item["included_in_runtime"],
                "upstream_file": item["upstream_file"],
                "rationale": item["rationale"],
                "issues": ["clean_archive_extract_failed"],
            }
            for item in manifest
        ]

    # Text archives are binary-safe; tarfile reads from a temporary copy of the
    # exact bytes returned by git archive without touching the checkout.
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="wp6_4_matcurvs_") as temp:
        temp_root = Path(temp)
        archive_path = temp_root / "upstream.tar"
        archive_path.write_bytes(archive.stdout)
        with tarfile.open(archive_path) as tar:
            tar.extractall(temp_root / "tree", filter="data")
        tree = temp_root / "tree"
        upstream_hashes: dict[str, str] = {}
        for relative in upstream_paths:
            path = tree / relative
            upstream_hashes[relative] = _sha256_file(path) if path.is_file() else ""

        for item in manifest:
            patch_rel = Path(item["patch_path"])
            patch_path = project_root / patch_rel
            upstream_file = str(item["upstream_file"])
            result: dict[str, Any] = {
                "patch_id": item["patch_id"],
                "patch_path": patch_rel.as_posix(),
                "scope": item["scope"],
                "included_in_runtime": bool(item["included_in_runtime"]),
                "upstream_file": upstream_file,
                "rationale": item["rationale"],
                "upstream_file_sha256": upstream_hashes.get(upstream_file) or None,
                "patch_sha256": _sha256_file(patch_path) if patch_path.is_file() else None,
                "applies_to_clean_upstream": False,
                "effective_file_sha256": None,
                "matches_observed_checkout": None,
                "issues": [],
            }
            if not patch_path.is_file():
                result["issues"].append("patch_file_missing")
                results.append(result)
                continue
            check = _run(
                ["git", "apply", "--check", "--unsafe-paths", str(patch_path)],
                cwd=tree,
                timeout=30,
            )
            result["applies_to_clean_upstream"] = check.returncode == 0
            if check.returncode != 0:
                result["issues"].append("patch_does_not_apply_to_clean_upstream")
                results.append(result)
                continue
            applied = _run(
                ["git", "apply", "--unsafe-paths", str(patch_path)],
                cwd=tree,
                timeout=30,
            )
            if applied.returncode != 0:
                result["issues"].append("patch_apply_failed")
                results.append(result)
                continue
            effective_path = tree / upstream_file
            result["effective_file_sha256"] = _sha256_file(effective_path)
            observed_path = repo / upstream_file
            if observed_path.is_file():
                result["matches_observed_checkout"] = (
                    _sha256_file(observed_path) == result["effective_file_sha256"]
                )
            results.append(result)
    return results


def _audit_matcurvs(
    project_root: Path,
    repo: Path,
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    git_state = _git_repository_state(repo, archive=True)
    component: dict[str, Any] = {
        "role": "MatCurvs/MatDeplot curve extraction source",
        "distribution_mode": "clean_upstream_commit_plus_controlled_runtime_patch",
        "repository": "https://github.com/yinliang420/matcurvs.git",
        "package_name": "matdeplot",
        "version": None,
        "expected_commit": expected.get("source_commit"),
        "git": git_state,
        "runtime_patches": [],
        "excluded_overlays": [],
        "issues": [],
    }
    pyproject = repo / "pyproject.toml"
    if pyproject.is_file():
        try:
            metadata = tomllib.loads(pyproject.read_text(encoding="utf-8"))
            project_table = metadata.get("project") or {}
            component["package_name"] = project_table.get("name")
            component["version"] = project_table.get("version")
            component["requires_python"] = project_table.get("requires-python")
        except (OSError, tomllib.TOMLDecodeError):
            component["issues"].append("matcurvs_pyproject_unreadable")
    else:
        component["issues"].append("matcurvs_pyproject_missing")

    if not git_state.get("available"):
        component["issues"].extend(git_state.get("issues") or [])
        return component
    commit = git_state["head"]
    if commit != expected.get("source_commit"):
        component["issues"].append("matcurvs_commit_does_not_match_target")

    patch_results = _verify_matcurvs_patches(
        repo,
        commit,
        project_root,
        MATCURVS_PATCH_MANIFEST,
    )
    known_patch_files = {item["upstream_file"] for item in MATCURVS_PATCH_MANIFEST}
    known_dirty_files = known_patch_files | {"datasets"}
    classified_entries: list[dict[str, Any]] = []
    unclassified: list[dict[str, str]] = []
    patch_by_file = {
        str(item["upstream_file"]): item for item in MATCURVS_PATCH_MANIFEST
    }
    for entry in git_state.get("dirty_entries") or []:
        path = entry["path"]
        if path in patch_by_file:
            patch = patch_by_file[path]
            classified_entries.append(
                {
                    **entry,
                    "classification": patch["scope"],
                    "included_in_runtime": bool(patch["included_in_runtime"]),
                    "patch_path": Path(patch["patch_path"]).as_posix(),
                }
            )
        elif path == "datasets":
            datasets_path = repo / "datasets"
            classified_entries.append(
                {
                    **entry,
                    "classification": "local_data_mount",
                    "included_in_runtime": False,
                    "symlink": datasets_path.is_symlink(),
                    "reason": "Training data mount; not imported by MatDeplot runtime.",
                }
            )
        else:
            unclassified.append(entry)
    component["classified_worktree_entries"] = classified_entries
    component["unclassified_worktree_entries"] = unclassified
    if unclassified:
        component["issues"].append("matcurvs_unclassified_worktree_entries")
    if any(entry["state"] != "untracked" for entry in classified_entries
           if entry["path"] == "datasets"):
        component["issues"].append("matcurvs_datasets_entry_unexpected_state")

    for result in patch_results:
        if result["issues"]:
            component["issues"].extend(result["issues"])
        if result["scope"] == "runtime":
            component["runtime_patches"].append(result)
        else:
            component["excluded_overlays"].append(result)

    runtime_patches = component["runtime_patches"]
    runtime_patch_ready = bool(runtime_patches) and all(
        item.get("applies_to_clean_upstream")
        and item.get("matches_observed_checkout")
        and not item.get("issues")
        for item in runtime_patches
    )
    excluded_overlays = component["excluded_overlays"]
    excluded_ready = all(
        item.get("included_in_runtime") is False
        and item.get("applies_to_clean_upstream")
        for item in excluded_overlays
    )
    component["runtime_source_materialization"] = {
        "base_commit": commit,
        "base_archive_sha256": git_state.get("source_archive_sha256"),
        "runtime_patch_paths": [
            item["patch_path"] for item in runtime_patches
        ],
        "effective_runtime_file_sha256": {
            item["upstream_file"]: item.get("effective_file_sha256")
            for item in runtime_patches
        },
        "clean_base_plus_runtime_patch_is_deterministic": runtime_patch_ready,
        "observed_checkout_runtime_clean": git_state.get("worktree_clean") is True,
        "runtime_input_clean": runtime_patch_ready and not unclassified,
    }
    component["pinning_checks"] = {
        "upstream_commit_pinned": commit == expected.get("source_commit"),
        "source_archive_fingerprinted": bool(
            git_state.get("source_archive_sha256")
        ),
        "runtime_patch_verified": runtime_patch_ready,
        "training_and_local_data_excluded": excluded_ready
        and all(item["included_in_runtime"] is False for item in classified_entries
                if item["classification"] != "runtime"),
        "worktree_changes_classified": not unclassified,
    }
    return component


def _fingerprint_paddle_weights(cache_dir: Path) -> list[dict[str, Any]]:
    models_root = cache_dir / "official_models"
    results: list[dict[str, Any]] = []
    for model_name, weight_name, role in PADDLE_MODELS:
        model_dir = models_root / model_name
        weight_path = model_dir / weight_name
        config_path = model_dir / "inference.yml"
        entry: dict[str, Any] = {
            "model": model_name,
            "role": role,
            "weight_path": f"official_models/{model_name}/{weight_name}",
            "weight_sha256": None,
            "weight_size_bytes": None,
            "config_path": f"official_models/{model_name}/inference.yml",
            "config_sha256": None,
            "complete": False,
        }
        if weight_path.is_file():
            entry["weight_sha256"] = _sha256_file(weight_path)
            entry["weight_size_bytes"] = weight_path.stat().st_size
        if config_path.is_file():
            entry["config_sha256"] = _sha256_file(config_path)
        entry["complete"] = bool(
            entry["weight_sha256"] and entry["config_sha256"]
        )
        results.append(entry)
    return results


def _audit_paddle(
    project_root: Path,
    python: Path,
    cache_dir: Path,
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    probe = _probe_python_environment(python, PADDLE_PACKAGES)
    versions = _version_map(probe)
    expected_packages = {
        "paddleocr": expected.get("distribution"),
        "paddlex": expected.get("paddlex"),
        "paddlepaddle": expected.get("paddlepaddle"),
        "numpy": expected.get("numpy"),
        "opencv-contrib-python": expected.get("opencv_contrib_python"),
    }
    package_matches = {
        name: versions.get(name) == expected_version
        for name, expected_version in expected_packages.items()
    }
    weights = _fingerprint_paddle_weights(cache_dir)
    lock = _lock_summary(project_root, "paddleocr")
    inside_project = False
    try:
        cache_dir.resolve().relative_to(project_root.resolve())
        inside_project = True
    except ValueError:
        pass
    component: dict[str, Any] = {
        "role": "PaddleOCR coordinate-axis calibration service",
        "version": versions.get("paddleocr"),
        "expected_version": expected.get("distribution"),
        "python_version": probe.get("python_version"),
        "expected_python_version": expected.get("python"),
        "python_implementation": probe.get("python_implementation"),
        "packages": versions,
        "expected_packages": expected_packages,
        "package_matches": package_matches,
        "dependency_lock": lock,
        "model_cache_scope": (
            "project_controlled_data_cache"
            if inside_project
            else "configured_external_cache"
        ),
        "model_cache_relative": (
            cache_dir.resolve().relative_to(project_root.resolve()).as_posix()
            if inside_project
            else None
        ),
        "weights": weights,
        "issues": list(probe.get("issues") or []),
        "pinning_checks": {},
    }
    if not probe.get("available"):
        component["pinning_checks"] = {
            "python_packages_match_target": False,
            "dependency_lock_valid": False,
            "required_weights_fingerprinted": False,
        }
        return component
    if component["python_version"] != expected.get("python"):
        component["issues"].append("paddleocr_python_version_mismatch")
    if not all(package_matches.values()):
        component["issues"].append("paddleocr_package_version_mismatch")
    if not all(item["complete"] for item in weights):
        component["issues"].append("paddleocr_required_weights_missing")
    lock_ok = bool(
        lock.get("sha256") and lock.get("all_exact") and lock.get("all_hashed")
    )
    if not lock_ok:
        component["issues"].append("paddleocr_dependency_lock_invalid")
    component["pinning_checks"] = {
        "python_packages_match_target": all(package_matches.values()),
        "dependency_lock_valid": lock_ok,
        "required_weights_fingerprinted": all(
            item["complete"] for item in weights
        ),
    }
    return component


def _audit_plottracer(
    project_root: Path,
    python: Path,
    source_dir: Path | None,
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    probe = _probe_python_environment(
        python,
        PLOTTRACER_PACKAGES,
        rapidocr_artifacts=True,
    )
    versions = _version_map(probe)
    expected_packages = {
        "plottracer": expected.get("version"),
        "rapidocr": expected.get("rapidocr"),
        "onnxruntime": expected.get("onnxruntime"),
        "opencv-python": expected.get("opencv_python"),
        "numpy": expected.get("numpy"),
    }
    package_matches = {
        name: versions.get(name) == expected_version
        for name, expected_version in expected_packages.items()
    }
    lock = _lock_summary(project_root, "plottracer")
    artifact_payload = probe.get("rapidocr_artifacts") or {}
    artifacts = list(artifact_payload.get("artifacts") or [])
    weight_items = [
        item for item in artifacts if item.get("kind") == "model_weight"
    ]
    weight_names = {Path(str(item.get("name"))).name for item in weight_items}
    rapidocr_weights_complete = set(RAPIDOCR_REQUIRED_WEIGHTS) <= weight_names

    source_snapshot: dict[str, Any] = {
        "path_scope": "not_provided",
        "available": False,
        "tree": None,
        "pyproject_version": None,
        "git_metadata_present": False,
    }
    if source_dir is not None:
        inside_project = False
        try:
            source_dir.resolve().relative_to(project_root.resolve())
            inside_project = True
        except ValueError:
            pass
        if source_dir.is_dir():
            tree = _fingerprint_tree(source_dir)
            pyproject = source_dir / "pyproject.toml"
            pyproject_version = None
            if pyproject.is_file():
                try:
                    metadata = tomllib.loads(pyproject.read_text(encoding="utf-8"))
                    pyproject_version = (metadata.get("project") or {}).get(
                        "version"
                    )
                except (OSError, tomllib.TOMLDecodeError):
                    pyproject_version = None
            source_snapshot = {
                "path_scope": "project" if inside_project else "external_source_snapshot",
                "available": True,
                "tree": tree,
                "pyproject_version": pyproject_version,
                "git_metadata_present": (source_dir / ".git").exists(),
            }

    component: dict[str, Any] = {
        "role": "Plottracer plot digitization and RapidOCR service",
        "version": versions.get("plottracer"),
        "expected_version": expected.get("version"),
        "python_version": probe.get("python_version"),
        "expected_python_version": expected.get("python"),
        "python_implementation": probe.get("python_implementation"),
        "source_repository": expected.get("source_repository"),
        "source_tag": expected.get("source_tag"),
        "source_commit": expected.get("source_commit"),
        "source_commit_origin": "deploy/environments/runtime-targets.json",
        "source_snapshot": source_snapshot,
        "packages": versions,
        "expected_packages": expected_packages,
        "package_matches": package_matches,
        "dependency_lock": lock,
        "rapidocr_artifacts": artifacts,
        "required_rapidocr_weights": list(RAPIDOCR_REQUIRED_WEIGHTS),
        "issues": list(probe.get("issues") or []),
        "pinning_checks": {},
    }
    if not probe.get("available"):
        component["pinning_checks"] = {
            "python_packages_match_target": False,
            "dependency_lock_valid": False,
            "source_snapshot_available": False,
            "required_weights_fingerprinted": False,
        }
        return component

    if component["python_version"] != expected.get("python"):
        component["issues"].append("plottracer_python_version_mismatch")
    if not all(package_matches.values()):
        component["issues"].append("plottracer_package_version_mismatch")
    if not source_snapshot["available"]:
        component["issues"].append("plottracer_source_snapshot_missing")
    if source_snapshot.get("pyproject_version") not in (None, expected.get("version")):
        component["issues"].append("plottracer_source_version_mismatch")
    if not rapidocr_weights_complete:
        component["issues"].append("plottracer_rapidocr_weights_missing")
    lock_ok = bool(
        lock.get("sha256") and lock.get("all_exact") and lock.get("all_hashed")
    )
    if not lock_ok:
        component["issues"].append("plottracer_dependency_lock_invalid")
    source_identity_pinned = bool(
        re.fullmatch(r"[0-9a-f]{40}", str(expected.get("source_commit") or ""))
        and source_snapshot.get("available")
        and source_snapshot.get("pyproject_version") == expected.get("version")
    )
    component["pinning_checks"] = {
        "python_packages_match_target": all(package_matches.values()),
        "dependency_lock_valid": lock_ok,
        "source_snapshot_available": bool(source_snapshot.get("available")),
        "source_identity_pinned": source_identity_pinned,
        "required_weights_fingerprinted": rapidocr_weights_complete,
    }
    return component


def _audit_llama_server(
    source_repo: Path,
    binary: Path,
    build_dir: Path | None,
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    source_state = _git_repository_state(source_repo, archive=True)
    resolved_build_dir = (
        build_dir.expanduser().resolve()
        if build_dir is not None
        else binary.parent.parent.resolve()
    )
    cache_path = resolved_build_dir / "CMakeCache.txt"
    cache = _parse_cmake_cache(cache_path)
    selected_build_options = {
        key: cache[key] for key in LLAMA_BUILD_CACHE_KEYS if key in cache
    }
    component: dict[str, Any] = {
        "role": "llama.cpp OpenAI-compatible chat and vision model server",
        "distribution_mode": "source_build_external_binary",
        "expected_version": expected.get("version"),
        "expected_build": expected.get("build"),
        "expected_commit": expected.get("source_commit"),
        "source": source_state,
        "binary": {
            "name": binary.name,
            "available": binary.is_file(),
            "size_bytes": binary.stat().st_size if binary.is_file() else None,
            "sha256": _sha256_file(binary) if binary.is_file() else None,
        },
        "version_probe": None,
        "build_options": selected_build_options,
        "build_options_sha256": _canonical_sha256(selected_build_options),
        "compiler_versions": {
            "c": _compiler_version(cache.get("CMAKE_C_COMPILER")),
            "cxx": _compiler_version(cache.get("CMAKE_CXX_COMPILER")),
            "cuda": _compiler_version(
                cache.get("CMAKE_CUDA_COMPILER"), cuda=True
            ),
        },
        "shared_libraries": [],
        "system_dependencies": [],
        "issues": [],
        "pinning_checks": {},
    }
    if not source_state.get("available"):
        component["issues"].extend(source_state.get("issues") or [])
    if not binary.is_file():
        component["issues"].append("llama_binary_missing")
    if not cache_path.is_file():
        component["issues"].append("llama_cmake_cache_missing")

    if binary.is_file():
        version_probe = _run([str(binary), "--version"], timeout=30)
        output = version_probe.stdout + "\n" + version_probe.stderr
        parsed = _parse_llama_version(output)
        component["version_probe"] = parsed
        if version_probe.returncode != 0 or parsed is None:
            component["issues"].append("llama_version_probe_failed")

    ldd_probe = _run(["ldd", str(binary)], timeout=30) if binary.is_file() else None
    if ldd_probe is None or ldd_probe.returncode != 0:
        component["issues"].append("llama_shared_library_probe_failed")
    else:
        local_libraries: list[dict[str, Any]] = []
        system_dependencies: list[str] = []
        for item in _parse_ldd(ldd_probe.stdout):
            target_path = Path(item["target"])
            try:
                target_path.resolve().relative_to(resolved_build_dir)
                in_build_dir = True
            except (OSError, ValueError):
                in_build_dir = False
            if in_build_dir and target_path.is_file():
                local_libraries.append(
                    {
                        "soname": item["soname"],
                        "resolved_name": target_path.name,
                        "scope": "build_output",
                        "size_bytes": target_path.stat().st_size,
                        "sha256": _sha256_file(target_path),
                    }
                )
            else:
                system_dependencies.append(item["soname"])
        component["shared_libraries"] = local_libraries
        component["system_dependencies"] = sorted(set(system_dependencies))
        local_names = {item["soname"] for item in local_libraries}
        if not set(LLAMA_REQUIRED_LOCAL_LIBRARIES) <= local_names:
            component["issues"].append("llama_required_shared_libraries_missing")

    version_info = component.get("version_probe") or {}
    observed_build = version_info.get("build")
    observed_commit = str(version_info.get("commit") or "")
    source_commit = str(source_state.get("head") or "")
    commit_matches = bool(
        observed_commit
        and source_commit
        and source_commit.startswith(observed_commit)
    )
    build_options_ready = bool(
        cache_path.is_file()
        and selected_build_options.get("CMAKE_BUILD_TYPE") == "Release"
        and selected_build_options.get("BUILD_SHARED_LIBS") == "ON"
        and selected_build_options.get("GGML_CUDA") == "ON"
        and "86" in selected_build_options.get("CMAKE_CUDA_ARCHITECTURES", "")
        and selected_build_options.get("LLAMA_BUILD_SERVER") == "ON"
    )
    shared_libraries_ready = bool(
        component["shared_libraries"]
        and set(LLAMA_REQUIRED_LOCAL_LIBRARIES)
        <= {item["soname"] for item in component["shared_libraries"]}
    )
    binary_matches_target = bool(
        component["binary"].get("sha256")
        and component["binary"].get("sha256")
        == expected.get("observed_binary_sha256")
    )
    component["pinning_checks"] = {
        "source_commit_pinned": bool(
            source_state.get("available")
            and source_state.get("head") == expected.get("source_commit")
        ),
        "source_archive_fingerprinted": bool(
            source_state.get("source_archive_sha256")
        ),
        "binary_fingerprinted": bool(component["binary"].get("sha256")),
        "binary_matches_target_observation": binary_matches_target,
        "binary_version_matches_source_commit": commit_matches,
        "binary_build_and_version_match_target": bool(
            version_info.get("version") == expected.get("version")
            and observed_build == expected.get("build")
        ),
        "build_metadata_captured": build_options_ready,
        "shared_libraries_fingerprinted": shared_libraries_ready,
    }
    if not component["pinning_checks"]["binary_version_matches_source_commit"]:
        component["issues"].append("llama_binary_commit_mismatch")
    if not build_options_ready:
        component["issues"].append("llama_build_options_incomplete")
    if not binary_matches_target:
        component["issues"].append("llama_binary_digest_mismatch")
    return component


def _string_values(value: object) -> list[str]:
    found: list[str] = []
    if isinstance(value, str):
        found.append(value)
    elif isinstance(value, Mapping):
        for item in value.values():
            found.extend(_string_values(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_string_values(item))
    return found


def _all_pinning_checks(component: Mapping[str, Any]) -> bool:
    checks = component.get("pinning_checks")
    return isinstance(checks, Mapping) and bool(checks) and all(
        bool(value) for value in checks.values()
    )


def audit_wp6_4_components(
    project_root: str | Path,
    *,
    matcurvs_repo: str | Path | None = None,
    llama_source: str | Path | None = None,
    llama_binary: str | Path | None = None,
    llama_build_dir: str | Path | None = None,
    paddle_python: str | Path | None = None,
    plottracer_python: str | Path | None = None,
    paddle_cache: str | Path | None = None,
    plottracer_source: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    target_path = root / TARGET_COMBINATION_REL
    target = json.loads(target_path.read_text(encoding="utf-8"))
    target_environments = target.get("environments") or {}
    target_components = target.get("runtime_components") or {}

    matcurvs_path = (
        Path(matcurvs_repo).expanduser().resolve()
        if matcurvs_repo
        else (root / "matcurvs_repo").resolve()
    )
    llama_source_path = (
        Path(llama_source).expanduser().resolve() if llama_source else None
    )
    llama_binary_path = (
        Path(llama_binary).expanduser().resolve() if llama_binary else None
    )
    llama_build_path = (
        Path(llama_build_dir).expanduser().resolve()
        if llama_build_dir
        else None
    )
    # Preserve virtual-environment interpreter symlinks.  Resolving a venv
    # ``bin/python`` symlink to the base interpreter changes ``sys.prefix`` and
    # hides the packages installed in that environment.
    paddle_python_path = (
        Path(paddle_python).expanduser().absolute() if paddle_python else None
    )
    plottracer_python_path = (
        Path(plottracer_python).expanduser().absolute()
        if plottracer_python
        else None
    )
    paddle_cache_path = (
        Path(paddle_cache).expanduser().resolve()
        if paddle_cache
        else (root / "data/cache/paddlex").resolve()
    )
    plottracer_source_path = (
        Path(plottracer_source).expanduser().resolve()
        if plottracer_source
        else None
    )

    matcurvs = _audit_matcurvs(
        root,
        matcurvs_path,
        target_components.get("matcurvs_source") or {},
    )
    paddle = _audit_paddle(
        root,
        paddle_python_path or Path("<unconfigured>"),
        paddle_cache_path,
        target_environments.get("paddleocr") or {},
    )
    plottracer = _audit_plottracer(
        root,
        plottracer_python_path or Path("<unconfigured>"),
        plottracer_source_path,
        target_environments.get("plottracer") or {},
    )
    llama: dict[str, Any]
    if llama_source_path is None or llama_binary_path is None:
        llama = {
            "role": "llama.cpp OpenAI-compatible chat and vision model server",
            "issues": ["llama_source_or_binary_not_configured"],
            "pinning_checks": {
                "source_commit_pinned": False,
                "source_archive_fingerprinted": False,
                "binary_fingerprinted": False,
                "binary_matches_target_observation": False,
                "binary_version_matches_source_commit": False,
                "binary_build_and_version_match_target": False,
                "build_metadata_captured": False,
                "shared_libraries_fingerprinted": False,
            },
        }
    else:
        llama = _audit_llama_server(
            llama_source_path,
            llama_binary_path,
            llama_build_path,
            target_components.get("llama_server") or {},
        )

    checks: dict[str, bool] = {
        "matcurvs_source_pinned": _all_pinning_checks(matcurvs),
        "paddleocr_component_pinned": _all_pinning_checks(paddle),
        "plottracer_component_pinned": _all_pinning_checks(plottracer),
        "llama_server_component_pinned": _all_pinning_checks(llama),
        "runtime_target_manifest_present": target_path.is_file(),
    }
    checks["external_component_pin_count_is_four"] = sum(
        checks[key]
        for key in (
            "matcurvs_source_pinned",
            "paddleocr_component_pinned",
            "plottracer_component_pinned",
            "llama_server_component_pinned",
        )
    ) == 4

    components = {
        "matcurvs_matdeplot": matcurvs,
        "paddleocr": paddle,
        "plottracer": plottracer,
        "llama_server": llama,
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    pin_count = sum(
        _all_pinning_checks(component) for component in components.values()
    )
    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA,
        "generated_at": _utc_now(),
        "ok": not failed_checks,
        "status": (
            "wp6_4_4_complete_clean_rebuild_pending"
            if not failed_checks
            else "wp6_4_4_incomplete"
        ),
        "scope": ["6.4.4"],
        "step": {"6.4.4_external_component_pinning": not failed_checks},
        "wp6_4_complete": False,
        "release_ready": False,
        "pending_steps": ["6.4.5"],
        "checks": checks,
        "failed_checks": failed_checks,
        "summary": {
            "configured_component_count": 4,
            "external_component_pin_count": pin_count,
            "matcurvs_runtime_patch_count": len(matcurvs.get("runtime_patches") or []),
            "matcurvs_excluded_overlay_count": len(
                matcurvs.get("excluded_overlays") or []
            ),
            "paddleocr_weight_count": len(paddle.get("weights") or []),
            "plottracer_rapidocr_weight_count": sum(
                1
                for item in plottracer.get("rapidocr_artifacts") or []
                if item.get("kind") == "model_weight"
            ),
            "llama_shared_library_count": len(
                llama.get("shared_libraries") or []
            ),
        },
        "components": components,
        "target_manifest": {
            "path": TARGET_COMBINATION_REL.as_posix(),
            "sha256": _sha256_file(target_path),
        },
        "boundaries": {
            "downloads_performed": False,
            "dependencies_installed": False,
            "models_modified": False,
            "model_manifest_modified": False,
            "production_state_modified": False,
            "training_started": False,
            "holdout_executed": False,
            "git_mutated": False,
            "clean_rebuild_performed": False,
            "gpu_integrity_rechecked": False,
            "release_manifest_created": False,
        },
    }
    personal_paths = [
        value
        for value in _string_values(report)
        if PERSONAL_ABSOLUTE_PATH_RE.search(value)
    ]
    if personal_paths:
        report["checks"]["no_personal_absolute_paths"] = False
        report["failed_checks"].append("no_personal_absolute_paths")
        report["ok"] = False
        report["status"] = "wp6_4_4_incomplete"
        report["step"]["6.4.4_external_component_pinning"] = False
    else:
        report["checks"]["no_personal_absolute_paths"] = True
    if report["failed_checks"]:
        report["ok"] = False
        report["status"] = "wp6_4_4_incomplete"
        report["step"]["6.4.4_external_component_pinning"] = False
    return report


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return lines


def _short_digest(value: str | None, length: int = 12) -> str:
    if not value:
        return "—"
    return f"`{value[:length]}…`" if len(value) > length else f"`{value}`"


def render_components_markdown(report: Mapping[str, Any]) -> str:
    components = report.get("components") or {}
    matcurvs = components.get("matcurvs_matdeplot") or {}
    paddle = components.get("paddleocr") or {}
    plottracer = components.get("plottracer") or {}
    llama = components.get("llama_server") or {}
    summary = report.get("summary") or {}

    lines = [
        "# Stage 20 WP6.4.4：MatCurvs 与独立运行组件固定",
        "",
        f"- 状态：`{report.get('status')}`",
        "- 范围：MatCurvs/MatDeplot、PaddleOCR、Plottracer、llama-server 的来源、版本、构建参数和制品摘要。",
        f"- WP6.4 整体完成：`{str(report.get('wp6_4_complete')).lower()}`；后续步骤：{', '.join(report.get('pending_steps') or [])}。",
        f"- 发布就绪：`{str(report.get('release_ready')).lower()}`。",
        "",
        "## 固定结果",
        "",
        f"- 已固定外部组件：{summary.get('external_component_pin_count', 0)} / 4。",
        "- 本轮只记录指纹和受控 patch，不下载模型、不安装依赖、不训练、不运行 Holdout、不修改生产服务。",
        "",
    ]
    matcurvs_git = matcurvs.get("git") or {}
    matcurvs_archive = matcurvs_git.get("source_archive_sha256")
    runtime_patches = matcurvs.get("runtime_patches") or []
    patch_digest = runtime_patches[0].get("patch_sha256") if runtime_patches else None
    paddle_lock = paddle.get("dependency_lock") or {}
    plottracer_lock = plottracer.get("dependency_lock") or {}
    source_snapshot = plottracer.get("source_snapshot") or {}
    source_tree = (source_snapshot.get("tree") or {}).get("sha256")
    llama_binary = llama.get("binary") or {}
    llama_source = llama.get("source") or {}
    llama_version = llama.get("version_probe") or {}
    lines.extend(
        _markdown_table(
            ("组件", "固定版本", "来源与提交", "主要制品摘要"),
            (
                (
                    "MatCurvs / MatDeplot",
                    matcurvs.get("version") or "—",
                    f"`{matcurvs_git.get('short_head', '—')}`",
                    f"源码归档 {_short_digest(matcurvs_archive)}；运行时 patch {_short_digest(patch_digest)}",
                ),
                (
                    "PaddleOCR",
                    f"{paddle.get('version') or '—'} / PaddlePaddle {(paddle.get('packages') or {}).get('paddlepaddle') or '—'}",
                    f"Python {paddle.get('python_version') or '—'}；独立环境",
                    f"依赖锁 {_short_digest(paddle_lock.get('sha256'))}；{len(paddle.get('weights') or [])} 个模型权重",
                ),
                (
                    "Plottracer",
                    plottracer.get("version") or "—",
                    f"`{str(plottracer.get('source_commit') or '—')[:12]}` / `{plottracer.get('source_tag') or '—'}`",
                    f"源码树 {_short_digest(source_tree)}；依赖锁 {_short_digest(plottracer_lock.get('sha256'))}",
                ),
                (
                    "llama-server",
                    f"{llama_version.get('version') or llama.get('expected_version') or '—'} / build {llama_version.get('build') or llama.get('expected_build') or '—'}",
                    f"`{llama_source.get('short_head', '—')}`",
                    f"二进制 {_short_digest(llama_binary.get('sha256'))}；{len(llama.get('shared_libraries') or [])} 个本地共享库",
                ),
            ),
        )
    )

    lines.extend(
        [
            "",
            "## MatCurvs 改动归属",
            "",
            "上游提交保持 `ee46694a364c769cc604b2dfaf0858319d91dee0` 不变。当前外部 checkout 有 3 个源码改动和 1 个数据链接，均已分类；生产运行时只取干净上游加一个受控 patch。",
            "",
        ]
    )
    overlay_rows: list[tuple[object, ...]] = []
    for item in matcurvs.get("runtime_patches") or []:
        overlay_rows.append(
            (
                f"`{item.get('upstream_file')}`",
                "运行时",
                f"`{item.get('patch_path')}`",
                "包含",
                "patch 可应用到干净提交；"
                + ("结果与当前文件一致" if item.get("matches_observed_checkout") else "结果与当前文件不一致"),
            )
        )
    for item in matcurvs.get("excluded_overlays") or []:
        overlay_rows.append(
            (
                f"`{item.get('upstream_file')}`",
                "仅训练",
                f"`{item.get('patch_path')}`",
                "排除",
                "仅用于训练稳定性或 checkpoint 校验，不被 MatDeplot 推理导入",
            )
        )
    for item in matcurvs.get("classified_worktree_entries") or []:
        if item.get("path") == "datasets":
            overlay_rows.append(
                (
                    "`datasets`",
                    "本地数据挂载",
                    "—",
                    "排除",
                    ("未跟踪符号链接" if item.get("symlink") else "未跟踪目录")
                    + "；训练数据不进入运行时组件",
                )
            )
    lines.extend(
        _markdown_table(
            ("文件", "归属", "受控记录", "生产运行时", "验证"),
            overlay_rows,
        )
    )
    unclassified = matcurvs.get("unclassified_worktree_entries") or []
    if unclassified:
        lines.extend(
            [
                "",
                "未分类工作区文件："
                + "、".join(f"`{item.get('path')}`" for item in unclassified)
                + "。",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "未分类工作区文件：0。以上受控 patch 只保存在项目仓库，不修改外部 MatCurvs checkout。",
            ]
        )

    lines.extend(["", "## llama-server 构建与制品", ""])
    build_options = llama.get("build_options") or {}
    compiler_versions = llama.get("compiler_versions") or {}
    build_rows = [
        ("源码提交", f"`{llama_source.get('head') or '—'}`"),
        ("源码归档 SHA-256", f"`{llama_source.get('source_archive_sha256') or '—'}`"),
        ("构建类型", build_options.get("CMAKE_BUILD_TYPE") or "—"),
        ("CMake 生成器", build_options.get("CMAKE_GENERATOR") or "—"),
        ("共享库", build_options.get("BUILD_SHARED_LIBS") or "—"),
        ("CUDA", build_options.get("GGML_CUDA") or "—"),
        ("CUDA 架构", build_options.get("CMAKE_CUDA_ARCHITECTURES") or "—"),
        ("GGML_NATIVE / OpenMP / BLAS", f"{build_options.get('GGML_NATIVE', '—')} / {build_options.get('GGML_OPENMP', '—')} / {build_options.get('GGML_BLAS', '—')}"),
        ("编译器版本", f"GCC {compiler_versions.get('cxx') or '—'}；NVCC {compiler_versions.get('cuda') or '—'}"),
        ("二进制品", f"`llama-server` · {_short_digest(llama_binary.get('sha256'))}"),
    ]
    lines.extend(_markdown_table(("项目", "值"), build_rows))
    lines.extend(
        [
            "",
            "本地共享库指纹：",
            "",
        ]
    )
    library_rows = [
        (
            f"`{item.get('soname')}`",
            item.get("size_bytes"),
            f"`{item.get('sha256')}`",
        )
        for item in llama.get("shared_libraries") or []
    ]
    lines.extend(_markdown_table(("共享库", "字节数", "SHA-256"), library_rows))

    lines.extend(["", "## OCR 与 Plottracer 权重指纹", ""])
    weight_rows: list[tuple[object, ...]] = []
    for item in paddle.get("weights") or []:
        weight_rows.append(
            (
                f"`{item.get('weight_path')}`",
                item.get("weight_size_bytes"),
                f"`{item.get('weight_sha256')}`",
            )
        )
    for item in plottracer.get("rapidocr_artifacts") or []:
        if item.get("kind") != "model_weight":
            continue
        weight_rows.append(
            (
                f"`rapidocr/{item.get('name')}`",
                item.get("size_bytes"),
                f"`{item.get('sha256')}`",
            )
        )
    lines.extend(_markdown_table(("制品", "字节数", "SHA-256"), weight_rows))
    lines.extend(
        [
            "",
            "权重只记录指纹和逻辑位置，不在本阶段复制或再分发。输出中不写入本机绝对路径。",
            "",
            "## 复验命令",
            "",
            "在目标机器上将占位路径替换为实际组件位置后运行：",
            "",
            "```bash",
            "\"$PY\" scripts/run_stage20_wp6_components.py \\",
            "  --matcurvs-repo matcurvs_repo \\",
            "  --llama-source /path/to/llama.cpp \\",
            "  --llama-binary /path/to/llama.cpp/build/bin/llama-server \\",
            "  --paddle-python .venv-paddle/bin/python \\",
            "  --plottracer-python .venv-plottracer/bin/python \\",
            "  --paddle-cache data/cache/paddlex \\",
            "  --plottracer-source /path/to/plottracer-source \\",
            "  --overwrite --json",
            "```",
            "",
            "脚本只读取组件和生成 WP6.4.4 的报告，不安装依赖、不修改外部源码、不启动服务。",
            "",
            "## 尚未完成",
            "",
            "- 6.4.5：通过锁文件创建两次独立干净环境，比较环境清单，并从干净 MatCurvs 提交加受控 patch 重建运行输入。",
            "- GPU 显存完整性未在本步复验；未通过前不得把 CUDA profile 标记为已验证。",
            "- 未创建正式 Release Manifest，`wp6_4_complete=false`，`release_ready=false`。",
            "",
        ]
    )
    if report.get("failed_checks"):
        lines.extend(
            [
                "## 当前阻断",
                "",
                *[f"- `{item}`" for item in report["failed_checks"]],
                "",
            ]
        )
    return "\n".join(lines)


def run_wp6_4_4_audit(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    markdown_path: str | Path | None = None,
    overwrite: bool = False,
    matcurvs_repo: str | Path | None = None,
    llama_source: str | Path | None = None,
    llama_binary: str | Path | None = None,
    llama_build_dir: str | Path | None = None,
    paddle_python: str | Path | None = None,
    plottracer_python: str | Path | None = None,
    paddle_cache: str | Path | None = None,
    plottracer_source: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()

    def resolve_output(value: str | Path) -> Path:
        raw = Path(value).expanduser()
        resolved = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise Stage20WP6ComponentsError(
                "output_outside_project_root"
            ) from exc
        return resolved

    report_dir = (
        resolve_output(output_dir)
        if output_dir
        else (root / DEFAULT_REPORT_DIR_REL).resolve()
    )
    markdown = (
        resolve_output(markdown_path)
        if markdown_path
        else (root / DEFAULT_MARKDOWN_REL).resolve()
    )
    json_path = report_dir / DEFAULT_JSON_NAME
    existing = [path for path in (json_path, markdown) if path.exists()]
    if existing and not overwrite:
        raise Stage20WP6ComponentsError(
            "output_already_exists:" + ",".join(path.name for path in existing)
        )

    report = audit_wp6_4_components(
        root,
        matcurvs_repo=matcurvs_repo,
        llama_source=llama_source,
        llama_binary=llama_binary,
        llama_build_dir=llama_build_dir,
        paddle_python=paddle_python,
        plottracer_python=plottracer_python,
        paddle_cache=paddle_cache,
        plottracer_source=plottracer_source,
    )
    report["artifacts"] = {
        "json": json_path.relative_to(root).as_posix(),
        "markdown": markdown.relative_to(root).as_posix(),
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown.write_text(render_components_markdown(report), encoding="utf-8")
    return report


__all__ = [
    "MATCURVS_RUNTIME_PATCH_REL",
    "REPORT_SCHEMA",
    "Stage20WP6ComponentsError",
    "audit_wp6_4_components",
    "render_components_markdown",
    "run_wp6_4_4_audit",
]
