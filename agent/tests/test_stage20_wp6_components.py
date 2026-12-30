from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import matcurvs_patch.runtime.stage20_wp6_components as wp6
from matcurvs_patch.runtime.stage20_wp6_components import (
    DEFAULT_JSON_NAME,
    DEFAULT_MARKDOWN_REL,
    DEFAULT_REPORT_DIR_REL,
    Stage20WP6ComponentsError,
    _fingerprint_tree,
    _parse_cmake_cache,
    _parse_git_status,
    _parse_ldd,
    _parse_llama_version,
    _verify_matcurvs_patches,
    audit_wp6_4_components,
    run_wp6_4_4_audit,
)


ROOT = Path(__file__).resolve().parents[2]


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )


def _fixture_target() -> dict:
    return {
        "schema_version": "mat-ai/stage20-wp6.4-runtime-targets/v1",
        "environments": {
            "paddleocr": {
                "python": "3.12.4",
                "distribution": "3.8.0",
                "paddlex": "3.8.0",
                "paddlepaddle": "3.2.1",
                "numpy": "2.3.5",
                "opencv_contrib_python": "4.10.0.84",
            },
            "plottracer": {
                "python": "3.14.10",
                "version": "0.2.0",
                "source_repository": "https://github.com/SMTG-Bham/plottracer.git",
                "source_tag": "v0.2.0",
                "source_commit": "b46ba8fafae2d69252b7e82f535037cbd39675fc",
                "rapidocr": "3.9.2",
                "onnxruntime": "1.32.0",
                "opencv_python": "5.1.0.95",
                "numpy": "2.5.5",
            },
        },
        "runtime_components": {
            "matcurvs_source": {
                "source_commit": "a" * 40,
            },
            "llama_server": {
                "version": "1.1.1-dev",
                "build": 13150,
                "source_commit": "b" * 40,
                "observed_binary_sha256": "c" * 64,
            },
        },
    }


def _fixture_project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    target = project / "deploy/environments/runtime-targets.json"
    _write_json(target, _fixture_target())
    for relative in (
        "deploy/requirements-paddle.lock.txt",
        "deploy/requirements-plottracer.lock.txt",
    ):
        source = ROOT / relative
        destination = project / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    return project


def _fake_pinning_component(
    *,
    pin_count: int = 3,
    runtime_patch: bool = False,
) -> dict:
    return {
        "issues": [],
        "pinning_checks": {f"check_{index}": True for index in range(pin_count)},
        "runtime_patches": [{"patch_sha256": "1" * 64}] if runtime_patch else [],
        "excluded_overlays": [],
        "weights": [{"weight_sha256": "2" * 64}],
        "rapidocr_artifacts": [],
        "shared_libraries": [],
    }


def test_wp6_4_4_parsers_capture_component_identity(tmp_path: Path) -> None:
    cache_path = tmp_path / "CMakeCache.txt"
    cache_path.write_text(
        "CMAKE_BUILD_TYPE:STRING=Release\n"
        "GGML_CUDA:BOOL=ON\n"
        "CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=86\n"
        "LLAMA_BUILD_SERVER:BOOL=ON\n",
        encoding="utf-8",
    )
    parsed_cache = _parse_cmake_cache(cache_path)
    assert parsed_cache["CMAKE_BUILD_TYPE"] == "Release"
    assert parsed_cache["GGML_CUDA"] == "ON"
    assert parsed_cache["CMAKE_CUDA_ARCHITECTURES"] == "86"

    version = _parse_llama_version(
        "version: 1.1.1-dev (build 13150, commit 0bc838c75)\n"
        "built with GNU 11.4.0 for Linux x86_64\n"
    )
    assert version == {
        "version": "1.1.1-dev",
        "build": 13150,
        "commit": "0bc838c75",
        "compiler": "GNU 11.4.0",
        "platform": "Linux x86_64",
    }

    ldd = _parse_ldd(
        "\tlinux-vdso.so.1 (0x0000000000000000)\n"
        "\tlibllama.so.1 => /opt/build/bin/libllama.so.1 (0x1)\n"
        "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x2)\n"
    )
    assert ldd == [
        {"soname": "libllama.so.1", "target": "/opt/build/bin/libllama.so.1"},
        {
            "soname": "libc.so.6",
            "target": "/lib/x86_64-linux-gnu/libc.so.6",
        },
    ]


def test_wp6_4_4_git_status_classification_is_unambiguous() -> None:
    entries = _parse_git_status(
        " M src/runtime.py\n"
        "?? datasets\n"
        "R  old.py -> new.py\n"
        " D removed.py\n"
    )
    assert entries == [
        {"path": "src/runtime.py", "code": " M", "state": "modified"},
        {"path": "datasets", "code": "??", "state": "untracked"},
        {"path": "new.py", "code": "R ", "state": "renamed"},
        {"path": "removed.py", "code": " D", "state": "deleted"},
    ]


def test_wp6_4_4_tree_fingerprint_is_deterministic_and_ignores_caches(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    (source / "src").mkdir(parents=True)
    (source / "src/__pycache__").mkdir()
    (source / "src/module.py").write_text("value = 1\n", encoding="utf-8")
    (source / "src/__pycache__/module.pyc").write_bytes(b"cache")
    first = _fingerprint_tree(source)
    second = _fingerprint_tree(source)

    assert first == second
    assert first["file_count"] == 1
    assert first["total_bytes"] == len(b"value = 1\n")
    assert len(first["sha256"]) == 64


def test_wp6_4_4_patch_must_apply_to_clean_commit_and_match_checkout(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "matcurvs"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.invalid")
    target_file = repo / "src/matdeplot/detectors.py"
    target_file.parent.mkdir(parents=True)
    target_file.write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "add", "src/matdeplot/detectors.py")
    _git(repo, "commit", "-m", "base")
    revision = _git(repo, "rev-parse", "HEAD").stdout.strip()

    target_file.write_text("VALUE = 2\n", encoding="utf-8")
    patch_text = _git(repo, "diff", "--", "src/matdeplot/detectors.py").stdout
    _git(repo, "checkout", "--", "src/matdeplot/detectors.py")
    patch_path = tmp_path / "project/runtime.patch"
    patch_path.parent.mkdir(parents=True)
    patch_path.write_text(patch_text, encoding="utf-8")
    target_file.write_text("VALUE = 2\n", encoding="utf-8")

    results = _verify_matcurvs_patches(
        repo,
        revision,
        tmp_path / "project",
        (
            {
                "patch_id": "runtime-patch",
                "patch_path": Path("runtime.patch"),
                "scope": "runtime",
                "included_in_runtime": True,
                "upstream_file": "src/matdeplot/detectors.py",
                "rationale": "fixture",
            },
        ),
    )

    assert results[0]["applies_to_clean_upstream"] is True
    assert results[0]["matches_observed_checkout"] is True
    assert results[0]["effective_file_sha256"] == hashlib.sha256(
        b"VALUE = 2\n"
    ).hexdigest()


def test_wp6_4_4_audit_aggregates_four_components_and_stays_unreleased(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _fixture_project(tmp_path)
    monkeypatch.setattr(
        wp6,
        "_audit_matcurvs",
        lambda *_args, **_kwargs: _fake_pinning_component(
            runtime_patch=True
        ),
    )
    monkeypatch.setattr(
        wp6,
        "_audit_paddle",
        lambda *_args, **_kwargs: _fake_pinning_component(),
    )
    monkeypatch.setattr(
        wp6,
        "_audit_plottracer",
        lambda *_args, **_kwargs: _fake_pinning_component(),
    )
    monkeypatch.setattr(
        wp6,
        "_audit_llama_server",
        lambda *_args, **_kwargs: _fake_pinning_component(),
    )

    report = audit_wp6_4_components(
        project,
        llama_source=tmp_path / "llama",
        llama_binary=tmp_path / "llama/bin/llama-server",
    )

    assert report["ok"] is True
    assert report["status"] == "wp6_4_4_complete_clean_rebuild_pending"
    assert report["step"] == {"6.4.4_external_component_pinning": True}
    assert report["wp6_4_complete"] is False
    assert report["release_ready"] is False
    assert report["pending_steps"] == ["6.4.5"]
    assert report["summary"]["external_component_pin_count"] == 4
    assert report["boundaries"]["clean_rebuild_performed"] is False
    assert report["boundaries"]["release_manifest_created"] is False


def test_wp6_4_4_probe_failure_cannot_count_as_pinned(
    tmp_path: Path,
) -> None:
    project = _fixture_project(tmp_path)
    report = audit_wp6_4_components(project)

    assert report["ok"] is False
    assert report["status"] == "wp6_4_4_incomplete"
    assert report["summary"]["external_component_pin_count"] == 0
    assert "matcurvs_source_pinned" in report["failed_checks"]
    assert "paddleocr_component_pinned" in report["failed_checks"]
    assert "plottracer_component_pinned" in report["failed_checks"]
    assert "llama_server_component_pinned" in report["failed_checks"]


def test_wp6_4_4_writer_preserves_boundaries_and_rejects_duplicate_or_escape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _fixture_project(tmp_path)
    monkeypatch.setattr(
        wp6,
        "audit_wp6_4_components",
        lambda *_args, **_kwargs: {
            "ok": True,
            "status": "wp6_4_4_complete_clean_rebuild_pending",
            "step": {"6.4.4_external_component_pinning": True},
            "wp6_4_complete": False,
            "release_ready": False,
            "pending_steps": ["6.4.5"],
            "checks": {},
            "failed_checks": [],
            "summary": {"external_component_pin_count": 4},
            "components": {},
            "target_manifest": {},
            "boundaries": {},
        },
    )
    monkeypatch.setattr(wp6, "render_components_markdown", lambda _report: "markdown\n")

    report = run_wp6_4_4_audit(project)

    json_path = project / DEFAULT_REPORT_DIR_REL / DEFAULT_JSON_NAME
    markdown_path = project / DEFAULT_MARKDOWN_REL
    assert report["artifacts"] == {
        "json": json_path.relative_to(project).as_posix(),
        "markdown": markdown_path.relative_to(project).as_posix(),
    }
    assert json_path.is_file() and markdown_path.is_file()
    assert "release_ready" in json.loads(json_path.read_text(encoding="utf-8"))

    with pytest.raises(Stage20WP6ComponentsError, match="output_already_exists"):
        run_wp6_4_4_audit(project)

    outside = tmp_path / "outside"
    with pytest.raises(Stage20WP6ComponentsError, match="output_outside_project_root"):
        run_wp6_4_4_audit(project, output_dir=outside, overwrite=True)
    assert not outside.exists()


def test_wp6_4_4_cli_reports_incomplete_without_creating_release(
    tmp_path: Path,
) -> None:
    project = _fixture_project(tmp_path)
    script = ROOT / "scripts/run_stage20_wp6_components.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--root", str(project), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1
    report = json.loads(completed.stdout)
    assert report["ok"] is False
    assert report["wp6_4_complete"] is False
    assert report["release_ready"] is False
    assert report["pending_steps"] == ["6.4.5"]


def test_wp6_4_4_checked_in_report_is_pinned_but_not_released() -> None:
    report_path = ROOT / DEFAULT_REPORT_DIR_REL / DEFAULT_JSON_NAME
    markdown_path = ROOT / DEFAULT_MARKDOWN_REL
    assert report_path.is_file()
    assert markdown_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["status"] == "wp6_4_4_complete_clean_rebuild_pending"
    assert report["wp6_4_complete"] is False
    assert report["release_ready"] is False
    assert report["summary"]["external_component_pin_count"] == 4
    assert report["checks"]["no_personal_absolute_paths"] is True
