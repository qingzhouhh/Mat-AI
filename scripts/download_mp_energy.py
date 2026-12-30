
import os
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

from mp_api.client import MPRester

API_KEY = os.environ.get("MP_API_KEY")
if not API_KEY:
    raise RuntimeError("请先设置环境变量 MP_API_KEY")

OUT = Path("data/external/raw/materials_project/energy_20261225")
OUT.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "material_id",
    "formula_pretty",
    "elements",
    "nelements",
    "nsites",
    "structure",
    "band_gap",
    "formation_energy_per_atom",
    "energy_above_hull",
    "is_stable",
    "density",
    "volume",
    "symmetry",
]

# 每种元素先下载最多 2,000 条，验证数据结构后再扩大
TASKS = {
    "lithium_compounds": ["Li"],
    "sodium_compounds": ["Na"],
}

manifest = {
    "source": "Materials Project",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "download_type": "energy_materials_candidate_raw",
    "tasks": {},
}

def to_dict(doc):
    if isinstance(doc, dict):
        return doc
    if hasattr(doc, "model_dump"):
        return doc.model_dump(mode="json")
    if hasattr(doc, "dict"):
        return doc.dict()
    return dict(doc)

with MPRester(API_KEY) as mpr:
    available = set(mpr.materials.summary.available_fields)
    missing = set(FIELDS) - available
    if missing:
        raise RuntimeError(f"MP 当前 API 不支持这些字段: {sorted(missing)}")

    all_unique = {}

    for name, elements in TASKS.items():
        print(f"\n开始下载 {name}: {elements}")

        docs = mpr.materials.summary.search(
            elements=elements,
            num_elements=(2, 5),
            fields=FIELDS,
            num_chunks=2,
            chunk_size=1000,
        )

        records = [to_dict(x) for x in docs]
        path = OUT / f"{name}.jsonl"

        with path.open("w", encoding="utf-8") as f:
            for row in records:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                mid = row.get("material_id")
                if mid:
                    all_unique[mid] = row

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["tasks"][name] = {
            "elements": elements,
            "raw_count": len(records),
            "file": str(path),
            "sha256": digest,
        }

        print(f"原始记录: {len(records)}")
        print(f"文件: {path}")

    merged = OUT / "energy_li_na_unique.jsonl"
    with merged.open("w", encoding="utf-8") as f:
        for row in all_unique.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest["unique_material_count"] = len(all_unique)
    manifest["merged_file"] = str(merged)
    manifest["merged_sha256"] = hashlib.sha256(
        merged.read_bytes()
    ).hexdigest()

manifest_path = OUT / "download_manifest.json"
manifest_path.write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\nLi/Na 下载完成")
print("去重材料数:", len(all_unique))
print("Manifest:", manifest_path)

