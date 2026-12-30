import os
import json
from pathlib import Path
from mp_api.client import MPRester

OUT = Path("data/external/raw/materials_project/energy_20261225/insertion_electrodes")
OUT.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "battery_type",
    "battery_formula",
    "working_ion",
    "num_steps",
    "framework",
    "framework_formula",
    "elements",
    "average_voltage",
    "capacity_grav",
    "capacity_vol",
    "energy_grav",
    "energy_vol",
    "max_delta_volume",
    "stability_charge",
    "stability_discharge",
    "id_charge",
    "id_discharge",
    "host_structure",
    "last_updated",
]

def to_dict(doc):
    if hasattr(doc, "model_dump"):
        return doc.model_dump(mode="json")
    if hasattr(doc, "dict"):
        return doc.dict()
    return dict(doc)

with MPRester(os.environ["MP_API_KEY"]) as mpr:
    endpoint = mpr.materials.insertion_electrodes

    for ion in ["Li", "Na"]:
        print(f"\n正在查询 {ion} 电极数据")

        docs = endpoint.search(
            working_ion=ion,
            num_chunks=1,
            chunk_size=100,
            fields=FIELDS,
            all_fields=False,
        )

        rows = [to_dict(doc) for doc in docs]

        output = OUT / f"{ion.lower()}_sample.jsonl"
        with output.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(f"{ion}: {len(rows)} 条")
        print(f"输出: {output}")

        if rows:
            print("字段:", list(rows[0].keys()))
            print("样例:", json.dumps(rows[0], ensure_ascii=False)[:1500])
