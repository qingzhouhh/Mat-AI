
#!/usr/bin/env python3
"""Audit and safely extract JARVIS-DFT 3D Figshare v11."""

import argparse
import hashlib
import json
import os
import platform
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

EXPECTED_SIZE = 48_447_610
EXPECTED_MD5 = "c3179161ef0d029cf1fa70da463aac6e"

DEFAULT_ZIP = Path(
    "data/external/raw/jarvis/energy_20261225/6815699.zip"
)
DEFAULT_OUTPUT = Path(
    "data/external/raw/jarvis/jdft_3d_v11"
)


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def safe_target(root, member):
    p = PurePosixPath(member)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unsafe ZIP path: {member}")

    target = (root / Path(*p.parts)).resolve()
    root = root.resolve()

    if target != root and root not in target.parents:
        raise ValueError(f"ZIP path escapes output directory: {member}")

    return target


def audit_zip(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    result = {
        "zip_path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "expected_size_bytes": EXPECTED_SIZE,
        "size_match": path.stat().st_size == EXPECTED_SIZE,
        "md5": digest(path, "md5"),
        "expected_md5": EXPECTED_MD5,
        "md5_match": digest(path, "md5") == EXPECTED_MD5,
        "sha256": digest(path, "sha256"),
    }

    with zipfile.ZipFile(path) as zf:
        bad = zf.testzip()
        result["zip_integrity"] = (
            "PASS" if bad is None else f"FAIL: {bad}"
        )
        result["members"] = [
            {
                "name": i.filename,
                "size_bytes": i.file_size,
                "compressed_bytes": i.compress_size,
                "is_dir": i.is_dir(),
            }
            for i in zf.infolist()
        ]

    return result


def extract_safely(zip_path, output):
    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}. "
            "Inspect manually; refusing to overwrite."
        )

    staging = output.with_name(output.name + ".extracting")
    if staging.exists():
        raise FileExistsError(
            f"Staging directory exists: {staging}. Inspect manually."
        )

    staging.mkdir(parents=True)

    try:
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                target = safe_target(staging, info.filename)

                # Reject symbolic links.
                mode = (info.external_attr >> 16) & 0xFFFF
                if (mode & 0o170000) == 0o120000:
                    raise ValueError(
                        f"Symlink is not allowed: {info.filename}"
                    )

                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue

                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as dst:
                    while chunk := src.read(8 * 1024 * 1024):
                        dst.write(chunk)

        os.replace(staging, output)

    except BaseException:
        # Keep staging for manual inspection.
        raise

    files = []
    for p in sorted(output.rglob("*")):
        if p.is_file():
            files.append({
                "path": str(p.relative_to(output)),
                "size_bytes": p.stat().st_size,
                "sha256": digest(p, "sha256"),
            })

    return {
        "output_dir": str(output.resolve()),
        "file_count": len(files),
        "files": files,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract after successful v11 checksum and ZIP checks.",
    )
    args = parser.parse_args()

    print("Auditing JARVIS-DFT 3D v11...")
    audit = audit_zip(args.zip)

    print("Size:", audit["size_bytes"])
    print("MD5:", audit["md5"])
    print("SHA256:", audit["sha256"])
    print("MD5 match:", audit["md5_match"])
    print("ZIP integrity:", audit["zip_integrity"])
    print("Members:", len(audit["members"]))

    manifest = {
        "dataset": "JARVIS-DFT 3D",
        "version": "v11",
        "doi": "10.6084/m9.figshare.6815699.v11",
        "license_declared_by_source": "CC BY 4.0",
        "license_review_status": "pending",
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "audit": audit,
        "extraction": None,
        "training_onboarded": False,
        "matcurvs_splits_modified": False,
    }

    if audit["zip_integrity"] != "PASS":
        raise RuntimeError("ZIP integrity test failed.")

    if not audit["md5_match"]:
        raise RuntimeError(
            "MD5 mismatch. Check whether this is the expected Figshare v11 file."
        )

    if args.extract:
        print("\nExtracting...")
        manifest["extraction"] = extract_safely(
            args.zip, args.output
        )

    manifest_path = args.zip.parent / "jarvis_3d_v11_manifest.json"
    atomic_json(manifest_path, manifest)

    print("\nManifest:", manifest_path)
    print("Done.")


if __name__ == "__main__":
    main()

