import os
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from mp_api.client import MPRester

OUT = Path("data/external/raw/materials_project/energy_20261225/insertion_electrodes")
OUT.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "battery_type", "battery_formula", "working_ion",
    "num_steps", "framework", "framework_formula",
    "elements", "average_voltage",
    "capacity_grav", "capacity_vol",
    "energy_grav", "energy_vol",
    "max_delta_volume",
    "stability_charge", "stability_discharge",
    "id_charge", "id_discharge",
    "host_structure", "last_updated",
]

def to_dict(doc):
    if hasattr(doc, "model_dump"):
        return doc.model_dump(mode="json")
    if hasattr(doc, "dict"):
        return doc.dict()
    return dict(doc)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = {
    "source": "Materials Project",
    "endpoint": "materials.insertion_electrodes",
    "download_time_utc": datetime.now(timezone.utc).isoformat(),
    "query": {},
    "files": {},
    "note": "Raw external data; not yet governed or approved for training/evaluation."
}

with MPRester(os.environ["MP_API_KEY"]) as mpr:
    endpoint = mpr.materials.insertion_electrodes

    for ion in ["Li", "Na"]:
        output = OUT / f"{ion.lower()}_insertion_electrodes.jsonl"

        # 不覆盖已有文件
        if output.exists():
            raise FileExistsError(
                f"{output} 已存在，请更换版本目录或先人工确认，禁止直接覆盖。"
            )

        count = 0
        with output.open("w", encoding="utf-8") as f:
            docs = endpoint.search(
                working_ion=ion,
                num_chunks=20,
                chunk_size=500,
                fields=FIELDS,
                all_fields=False,
            )

            for doc in docs:
                row = to_dict(doc)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1

        manifest["query"][ion] = {
            "working_ion": ion,
            "num_chunks": 20,
            "chunk_size": 500,
            "fields": FIELDS,
            "downloaded_records": count,
        }

        manifest["files"][output.name] = {
            "records": count,
            "size_bytes": output.stat().st_size,
            "sha256": sha256(output),
        }

        print(f"{ion}: {count} 条")

manifest_path = OUT / "download_manifest.json"
if manifest_path.exists():
    raise FileExistsError(f"{manifest_path} 已存在，禁止覆盖")

manifest_path.write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n下载完成，Manifest:", manifest_path)
