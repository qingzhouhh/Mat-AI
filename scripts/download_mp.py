##下载mp数据库
##export MP_API_KEY="你的API_KEY"


import os
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

from mp_api.client import MPRester


# ============================================================
# 1. 配置
# ============================================================

API_KEY = os.getenv("MP_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "未检测到 MP_API_KEY，请先设置 Materials Project API Key"
    )

# 每种材料体系最多下载的数量
# num_chunks * chunk_size = 每类最大请求数量
MATERIAL_SYSTEMS = {
    "oxides": {
        "element": "O",
        "num_chunks": 5,
        "chunk_size": 1000,
    },
    "nitrides": {
        "element": "N",
        "num_chunks": 3,
        "chunk_size": 1000,
    },
    "carbides": {
        "element": "C",
        "num_chunks": 3,
        "chunk_size": 1000,
    },
    "borides": {
        "element": "B",
        "num_chunks": 2,
        "chunk_size": 1000,
    },
    "fluorides": {
        "element": "F",
        "num_chunks": 2,
        "chunk_size": 1000,
    },
    "sulfides": {
        "element": "S",
        "num_chunks": 3,
        "chunk_size": 1000,
    },
}

# 只获取材料结构和基础性质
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

# 每次运行创建独立目录，不覆盖以前的下载
RUN_DATE = datetime.now(timezone.utc).strftime("%Y%m%d")

OUT = Path(
    f"data/external/raw/materials_project/mp_ceramics_{RUN_DATE}"
)

OUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. 工具函数
# ============================================================

def normalize_record(doc):
    """兼容 Pydantic 对象和字典返回值。"""
    if isinstance(doc, dict):
        return doc

    if hasattr(doc, "model_dump"):
        return doc.model_dump(mode="json")

    if hasattr(doc, "dict"):
        return doc.dict()

    raise TypeError(f"无法处理的数据类型: {type(doc)}")


def write_jsonl(path, records):
    """逐条写入 JSONL。"""
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    default=str
                ) + "\n"
            )


def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


# ============================================================
# 3. 下载
# ============================================================

category_stats = {}
unique_ids = set()
total_downloaded = 0

merged_file = OUT / "mp_ceramics_all_unique.jsonl"

with MPRester(
    API_KEY,
    monty_decode=False,
    use_document_model=False,
) as mpr:

    with merged_file.open("w", encoding="utf-8") as merged:

        for category, config in MATERIAL_SYSTEMS.items():

            element = config["element"]

            print("\n" + "=" * 60)
            print(f"开始下载: {category} ({element})")
            print("=" * 60)

            docs = mpr.materials.summary.search(
                elements=[element],
                num_elements=(2, 5),
                fields=FIELDS,
                num_chunks=config["num_chunks"],
                chunk_size=config["chunk_size"],
            )

            records = [
                normalize_record(doc)
                for doc in docs
            ]

            category_file = OUT / f"{category}.jsonl"

            write_jsonl(category_file, records)

            new_count = 0
            duplicate_count = 0

            for record in records:

                material_id = record.get("material_id")

                if not material_id:
                    continue

                if material_id in unique_ids:
                    duplicate_count += 1
                    continue

                unique_ids.add(material_id)

                merged.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        default=str
                    ) + "\n"
                )

                new_count += 1

            category_stats[category] = {
                "element": element,
                "record_count": len(records),
                "new_unique_count": new_count,
                "duplicate_count": duplicate_count,
                "file": category_file.name,
                "sha256": sha256_file(category_file),
            }

            total_downloaded += len(records)

            print("原始记录数:", len(records))
            print("新增唯一材料:", new_count)
            print("重复记录:", duplicate_count)
            print("文件:", category_file)


# ============================================================
# 4. 生成 Manifest
# ============================================================

manifest = {
    "source": "Materials Project",
    "database": "materials.summary",
    "retrieved_at": datetime.now(timezone.utc).isoformat(),
    "run_date": RUN_DATE,
    "query_fields": FIELDS,
    "material_systems": MATERIAL_SYSTEMS,
    "category_stats": category_stats,
    "total_raw_records": total_downloaded,
    "total_unique_records": len(unique_ids),
    "merged_file": merged_file.name,
    "merged_sha256": sha256_file(merged_file),
    "deduplication_key": "material_id",
    "note": (
        "Raw API records. Category queries overlap; "
        "merged file contains unique material_id records."
    ),
}

manifest_file = OUT / "download_manifest.json"

manifest_file.write_text(
    json.dumps(
        manifest,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("\n" + "=" * 60)
print("Materials Project 下载完成")
print("=" * 60)
print("原始记录总数:", total_downloaded)
print("去重后材料数:", len(unique_ids))
print("输出目录:", OUT)
print("Manifest:", manifest_file)

