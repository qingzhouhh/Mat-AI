
#!/usr/bin/env python3
"""Download selected official Matbench v0.1 task files."""

import argparse
import gzip
import hashlib
import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_URL = "https://ml.materialsproject.org/projects"

TASKS = {
    "matbench_glass": {
        "records": 5680,
        "target": "gfa",
        "type": "classification/composition",
    },
    "matbench_dielectric": {
        "records": 4764,
        "target": "n",
        "type": "regression/structure",
    },
    "matbench_phonons": {
        "records": 1265,
        "target": "last phdos peak",
        "type": "regression/structure",
    },
    "matbench_mp_e_form": {
        "records": 132752,
        "target": "e_form",
        "type": "regression/structure",
    },
    "matbench_mp_gap": {
        "records": 106113,
        "target": "gap pbe",
        "type": "regression/structure",
    },
    "matbench_log_kvrh": {
        "records": 10987,
        "target": "log10(K_VRH)",
        "type": "regression/structure",
    },
    "matbench_log_gvrh": {
        "records": 10987,
        "target": "log10(G_VRH)",
        "type": "regression/structure",
    },
}

OPTIONAL_TASKS = {
    "matbench_expt_gap": {
        "records": 4604,
        "target": "gap expt",
        "type": "regression/composition",
    }
}


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def validate_gzip_json(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)

    info = {
        "json_valid": True,
        "root_type": type(data).__name__,
    }

    if isinstance(data, dict):
        info["top_level_keys"] = list(data.keys())[:50]
    elif isinstance(data, list):
        info["top_level_length"] = len(data)

    return info


def download_one(name, metadata, output_dir, retries):
    filename = f"{name}.json.gz"
    output = output_dir / filename
    url = f"{BASE_URL}/{filename}"

    if output.exists():
        print(f"[EXISTS] {name}; validating existing file")
        validation = validate_gzip_json(output)
        return {
            "name": name,
            "url": url,
            "path": str(output),
            "status": "already_exists_validated",
            "size_bytes": output.stat().st_size,
            "sha256": sha256_file(output),
            "validation": validation,
            **metadata,
        }

    temp = output.with_suffix(output.suffix + ".part")
    last_error = None

    for attempt in range(1, retries + 1):
        try:
            print(f"[DOWNLOAD] {name} ({attempt}/{retries})")
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mat-AI-dataset-downloader/1.0"},
            )

            with urllib.request.urlopen(req, timeout=120) as response:
                with temp.open("wb") as dst:
                    while True:
                        chunk = response.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        dst.write(chunk)

            validation = validate_gzip_json(temp)
            os.replace(temp, output)

            print(
                f"[OK] {name}: {output.stat().st_size:,} bytes"
            )

            return {
                "name": name,
                "url": url,
                "path": str(output),
                "status": "downloaded_and_validated",
                "size_bytes": output.stat().st_size,
                "sha256": sha256_file(output),
                "validation": validation,
                **metadata,
            }

        except Exception as exc:
            last_error = repr(exc)
            print(f"[ERROR] {name}: {last_error}")
            if attempt < retries:
                time.sleep(min(5 * attempt, 30))

    # Preserve partial download for inspection.
    return {
        "name": name,
        "url": url,
        "path": str(output),
        "status": "failed",
        "error": last_error,
        "partial_file": str(temp) if temp.exists() else None,
        **metadata,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/external/benchmarks/matbench_v0.1/raw"),
    )
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--include-expt-gap",
        action="store_true",
        help="Also download experimental band-gap task.",
    )
    args = parser.parse_args()

    tasks = dict(TASKS)
    if args.include_expt_gap:
        tasks.update(OPTIONAL_TASKS)

    args.output.mkdir(parents=True, exist_ok=True)

    manifest = {
        "dataset": "Matbench",
        "version": "v0.1",
        "source": "https://matbench.materialsproject.org/",
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "tasks": {},
        "dataset_role": "evaluation_benchmark",
        "training_onboarded": False,
        "matcurvs_splits_modified": False,
    }

    for name, metadata in tasks.items():
        result = download_one(
            name, metadata, args.output, args.retries
        )
        manifest["tasks"][name] = result

        atomic_json(
            args.output.parent / "download_manifest.json",
            manifest,
        )

    success = sum(
        v["status"] in (
            "downloaded_and_validated",
            "already_exists_validated",
        )
        for v in manifest["tasks"].values()
    )
    failed = len(tasks) - success

    print("\n" + "=" * 60)
    print("Matbench download finished")
    print("Success:", success)
    print("Failed:", failed)
    print("Manifest:", args.output.parent / "download_manifest.json")
    print("=" * 60)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

