from __future__ import annotations

import json
from pathlib import Path

from scripts.audit_paper_grouped_cv import (
    audit_manifest,
    audit_trainer_definition,
    build_report,
)


def _paper_id(index: int) -> str:
    return f"{index:064x}"


def _panel_id(paper_index: int, panel_index: int) -> str:
    return f"{_paper_id(paper_index)}_{panel_index}"


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def _write_manifest(
    path: Path,
    rows: list[dict],
    *,
    split: str = "train",
) -> Path:
    return _write_json(path, {"split": split, "panels": rows})


def test_clean_manifest_confirms_paper_grouped_cv_and_hold_disjointness(
    tmp_path,
) -> None:
    rows = [
        {"image_id": _panel_id(1, 1), "paper_id": _paper_id(1)},
        {"image_id": _panel_id(1, 2), "paper_id": _paper_id(1)},
        {"image_id": _panel_id(1, 3), "paper_id": _paper_id(1)},
        {"image_id": _panel_id(2, 1), "paper_id": _paper_id(2)},
        {"image_id": _panel_id(3, 1), "paper_id": _paper_id(3)},
        {"image_id": _panel_id(4, 1), "paper_id": _paper_id(4)},
        {"image_id": _panel_id(5, 1), "paper_id": _paper_id(5)},
    ]
    manifest = _write_manifest(tmp_path / "train.json", rows)
    hold = tmp_path / "hold.txt"
    hold.write_text(_panel_id(99, 1) + "\n", encoding="utf-8")

    report = build_report([manifest], [], [hold], folds=5)
    item = report["manifests"][0]

    assert report["summary"]["passed"] is True
    assert item["classification"] == "paper_grouped_cv_clean"
    assert item["group_granularity"] == "paper"
    assert item["panels"] == 7
    assert item["papers"] == 5
    assert item["groups"] == 5
    assert item["group_size_distribution"] == {"1": 4, "3": 1}
    assert item["cv"]["max_group_train_test_overlap"] == 0
    assert item["cv"]["max_paper_train_test_overlap"] == 0
    assert item["cv"]["leaked_test_panels"] == 0
    # 反事实的逐行随机 KFold 会把同一论文拆到 train/test，证明分组是必要的。
    assert item["random_row_cv_control"]["would_leak_same_paper"] is True
    assert item["hold_checks"][0]["panel_overlap_count"] == 0
    assert item["hold_checks"][0]["paper_overlap_count"] == 0
    assert item["hold_checks"][0]["passed"] is True


def test_audit_detects_image_level_groups_leaking_same_paper(tmp_path) -> None:
    # 人为把 CV group 设成 image_id：GroupKFold 自身不再重叠 group，却会把
    # 同一论文的多个 panel 拆到 train/test。审计必须按 canonical paper 抓住它。
    rows = []
    for panel_index in (1, 2, 3):
        image_id = _panel_id(1, panel_index)
        rows.append({
            "image_id": image_id,
            "paper_id": _paper_id(1),
            "group_id": image_id,
        })
    for paper_index in (2, 3, 4, 5):
        image_id = _panel_id(paper_index, 1)
        rows.append({
            "image_id": image_id,
            "paper_id": _paper_id(paper_index),
            "group_id": image_id,
        })
    manifest = _write_manifest(tmp_path / "leaky.json", rows)

    item = audit_manifest(
        manifest,
        folds=5,
        group_field="group_id",
    )

    assert item["passed"] is False
    assert item["group_granularity"] == "image"
    assert item["cv"]["max_group_train_test_overlap"] == 0
    assert item["cv"]["max_paper_train_test_overlap"] > 0
    assert item["cv"]["leaked_test_panels"] > 0
    assert item["classification"] == "image_level_grouping_with_paper_leakage"
    assert item["classification"] != "paper_grouped_cv_clean"


def test_audit_does_not_call_unique_image_groups_paper_grouped(tmp_path) -> None:
    # 即使一图一论文时 paper overlap 碰巧为 0，显式 group=image_id 仍不能
    # 证明论文级泛化；审计必须报告图片级分组失败，而不是误报 paper CV。
    rows = []
    for paper_index in range(1, 6):
        image_id = _panel_id(paper_index, 1)
        rows.append({
            "image_id": image_id,
            "paper_id": _paper_id(paper_index),
            "group_id": image_id,
        })
    manifest = _write_manifest(tmp_path / "image_groups.json", rows)

    item = audit_manifest(
        manifest,
        folds=5,
        group_field="group_id",
    )

    assert item["group_granularity"] == "image"
    assert item["cv"]["max_paper_train_test_overlap"] == 0
    assert item["classification"] == "image_level_grouping_not_paper_grouped"
    assert item["passed"] is False


def test_hold_audit_detects_same_paper_leakage(tmp_path) -> None:
    rows = [
        {"image_id": _panel_id(1, 1), "paper_id": _paper_id(1)},
        {"image_id": _panel_id(1, 2), "paper_id": _paper_id(1)},
        {"image_id": _panel_id(2, 1), "paper_id": _paper_id(2)},
    ]
    manifest = _write_manifest(tmp_path / "train.json", rows)
    hold = tmp_path / "hold.txt"
    # panel 号不同，但论文 SHA 与训练集共享，仍然是论文级泄漏。
    hold.write_text(_panel_id(1, 99) + "\n", encoding="utf-8")

    report = build_report([manifest], [], [hold], folds=2)
    item = report["manifests"][0]

    assert item["cv"]["max_paper_train_test_overlap"] == 0
    assert item["hold_checks"][0]["panel_overlap_count"] == 0
    assert item["hold_checks"][0]["paper_overlap_count"] == 1
    assert item["hold_checks"][0]["passed"] is False
    assert item["hold_clean"] is False
    assert item["passed"] is False
    assert report["summary"]["passed"] is False


def test_trainer_static_audit_distinguishes_paper_cv_from_random_split(
    tmp_path,
) -> None:
    good = tmp_path / "good_trainer.py"
    good.write_text(
        """
import numpy as np
from sklearn.model_selection import GroupKFold
groups = np.asarray([row["paper_id"] for row in rows])
GroupKFold(n_splits=5).split(X, groups=groups)
""",
        encoding="utf-8",
    )
    bad = tmp_path / "bad_trainer.py"
    bad.write_text(
        """
from sklearn.model_selection import train_test_split
train, test = train_test_split(rows, test_size=0.2)
""",
        encoding="utf-8",
    )
    wrong_group = tmp_path / "wrong_group.py"
    wrong_group.write_text(
        """
import numpy as np
from sklearn.model_selection import GroupKFold
groups = np.asarray(image_ids)
GroupKFold(n_splits=5).split(X, groups=groups)
""",
        encoding="utf-8",
    )

    good_report = audit_trainer_definition(good)
    bad_report = audit_trainer_definition(bad)
    wrong_report = audit_trainer_definition(wrong_group)

    assert good_report["classification"] == "paper_grouped_cv"
    assert good_report["strategy"] == "explicit_paper_id_group"
    assert good_report["passed"] is True
    assert bad_report["classification"] == "unsupported_random_split"
    assert bad_report["passed"] is False
    assert wrong_report["classification"] == "unverified_grouped_cv"
    assert wrong_report["passed"] is False
