import json
from pathlib import Path
from collections import Counter

from pymatgen.core import Structure

ROOT = Path(
    "data/external/raw/materials_project/energy_20261225/"
    "insertion_electrodes"
)

FILES = [
    ROOT / "li_sample.jsonl",
    ROOT / "na_sample.jsonl",
]

KEY_FIELDS = [
    "working_ion",
    "battery_formula",
    "framework_formula",
    "average_voltage",
    "capacity_grav",
    "capacity_vol",
    "energy_grav",
    "energy_vol",
    "max_delta_volume",
    "id_charge",
    "id_discharge",
    "host_structure",
]

def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

for path in FILES:
    rows = load_jsonl(path)
    print(f"\n{'=' * 60}")
    print(f"文件: {path.name}")
    print(f"记录数: {len(rows)}")

    # 1. 字段缺失统计
    for field in KEY_FIELDS:
        missing = sum(
            row.get(field) is None
            for row in rows
        )
        print(f"{field}: 缺失 {missing}/{len(rows)}")

    # 2. 关联材料 ID 重复检查
    charge_ids = [r.get("id_charge") for r in rows]
    discharge_ids = [r.get("id_discharge") for r in rows]

    print("id_charge 重复数:",
          len(charge_ids) - len(set(charge_ids)))
    print("id_discharge 重复数:",
          len(discharge_ids) - len(set(discharge_ids)))

    # 3. 工作离子分布
    print("working_ion 分布:",
          dict(Counter(r.get("working_ion") for r in rows)))

    # 4. 结构解析检查
    structure_ok = 0
    structure_failed = 0

    for row in rows:
        raw = row.get("host_structure")
        if not raw:
            structure_failed += 1
            continue

        try:
            structure = Structure.from_dict(raw)
            if len(structure) > 0:
                structure_ok += 1
            else:
                structure_failed += 1
        except Exception as e:
            structure_failed += 1

    print(f"结构解析成功: {structure_ok}")
    print(f"结构解析失败: {structure_failed}")

    # 5. 关键数值范围
    for field in [
        "average_voltage",
        "capacity_grav",
        "capacity_vol",
        "energy_grav",
        "energy_vol",
        "max_delta_volume",
    ]:
        values = [
            r[field] for r in rows
            if isinstance(r.get(field), (int, float))
        ]

        if values:
            print(
                f"{field}: min={min(values):.6g}, "
                f"max={max(values):.6g}, "
                f"count={len(values)}"
            )
