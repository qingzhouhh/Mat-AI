import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

from jarvis.db.figshare import data
from jarvis.core.atoms import Atoms

OUT = Path("data/external/raw/jarvis/energy_20261225")
OUT.mkdir(parents=True, exist_ok=True)

RAW = OUT / "dft_3d_raw.json"
ENERGY = OUT / "energy_candidates.jsonl"
LI = OUT / "li_candidates.jsonl"
NA = OUT / "na_candidates.jsonl"
MANIFEST = OUT / "download_manifest.json"

# 防止误覆盖
for p in [RAW, ENERGY, LI, NA, MANIFEST]:
    if p.exists():
        raise FileExistsError(f"文件已存在，拒绝覆盖：{p}")

print("开始获取 JARVIS dft_3d ...")
records = data("dft_3d")
print("总记录数:", len(records))

# 保留完整原始数据
RAW.write_text(
    json.dumps(records, ensure_ascii=False),
    encoding="utf-8"
)

candidate_elements = {
    "Li", "Na", "O", "S", "P", "F", "Cl", "Br", "I",
    "Fe", "Co", "Ni", "Mn", "V", "Ti", "Cu", "Mo",
    "W", "Bi", "Te", "Sb", "Se", "Sn", "Zr", "Al"
}

energy_rows = []
li_rows = []
na_rows = []
invalid_structure = 0

for row in records:
    try:
        atoms = Atoms.from_dict(row["atoms"])
        elements = sorted(set(atoms.elements))
    except Exception:
        invalid_structure += 1
        continue

    matched = set(elements) & candidate_elements
    if not matched:
        continue

    item = {
        **row,
        "_mat_ai": {
            "matched_elements": sorted(matched),
            "source_dataset": "JARVIS-dft_3d",
        }
    }

    energy_rows.append(item)

    if "Li" in elements:
        li_rows.append(item)

    if "Na" in elements:
        na_rows.append(item)

def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

write_jsonl(ENERGY, energy_rows)
write_jsonl(LI, li_rows)
write_jsonl(NA, na_rows)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

files = {}
for p in [RAW, ENERGY, LI, NA]:
    files[p.name] = {
        "size_bytes": p.stat().st_size,
        "sha256": sha256(p),
    }

manifest = {
    "source": "JARVIS",
    "dataset": "dft_3d",
    "download_time_utc": datetime.now(timezone.utc).isoformat(),
    "total_records": len(records),
    "energy_candidates": len(energy_rows),
    "li_candidates": len(li_rows),
    "na_candidates": len(na_rows),
    "invalid_structure": invalid_structure,
    "element_filter": sorted(candidate_elements),
    "files": files,
    "license_status": "pending_review",
    "governance_status": "raw_only",
    "training_status": "not_onboarded",
}

MANIFEST.write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n下载和初步提取完成")
print("总数据:", len(records))
print("能源候选:", len(energy_rows))
print("Li 候选:", len(li_rows))
print("Na 候选:", len(na_rows))
print("结构解析失败:", invalid_structure)
print("Manifest:", MANIFEST)
