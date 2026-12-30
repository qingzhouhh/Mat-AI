import json
import csv
from pathlib import Path

ROOT = Path(
    "data/external/raw/materials_project/energy_20261225/"
    "insertion_electrodes"
)

FILES = [
    ROOT / "li_sample.jsonl",
    ROOT / "na_sample.jsonl",
]

RULES = {
    "average_voltage": lambda x: x <= 0 or x > 6,
    "energy_grav": lambda x: x < 0,
    "energy_vol": lambda x: x < 0,
    "max_delta_volume": lambda x: x > 1,
}

OUTPUT = ROOT / "outlier_candidates.csv"

results = []

for path in FILES:
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)

            for field, rule in RULES.items():
                value = row.get(field)

                if isinstance(value, (int, float)) and rule(value):
                    results.append({
                        "source_file": path.name,
                        "working_ion": row.get("working_ion"),
                        "battery_formula": row.get("battery_formula"),
                        "framework_formula": row.get("framework_formula"),
                        "id_charge": row.get("id_charge"),
                        "id_discharge": row.get("id_discharge"),
                        "field": field,
                        "value": value,
                        "battery_type": row.get("battery_type"),
                        "last_updated": row.get("last_updated"),
                    })

fields = [
    "source_file", "working_ion",
    "battery_formula", "framework_formula",
    "id_charge", "id_discharge",
    "field", "value", "battery_type",
    "last_updated",
]

with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

print("异常候选记录数:", len(results))
print("输出文件:", OUTPUT)
