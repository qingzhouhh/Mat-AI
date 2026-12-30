
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Materials Project expanded data downloader and local Summary converter.

功能：
1. 按 endpoint 分别保存 JSONL，保留原始字段。
2. 支持全量集合查询（num_chunks=None）。
3. 单个 endpoint 失败不影响其他 endpoint。
4. 支持断点续跑和 --force。
5. Summary 优先使用本地 Parquet 分批转换，避免 MPDataset 逐行迭代。
6. 自动识别 Arrow Map 字段并转换为 JSON object。
7. 生成 SHA256 和 download_manifest.json。
8. 只写入 data/external/raw/materials_project。

安全边界：
- 不执行训练集划分。
- 不修改 MatCurvs Train/Validation/locked Holdout。
- 不对原始记录进行去重、异常值过滤或字段丢弃。
- 不自动将数据纳入训练集。
"""

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
import math
import numbers

from datetime import datetime, timezone
from pathlib import Path

from mp_api.client import MPRester
from datetime import date, datetime

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_OUTPUT = (
    ROOT
    / "data"
    / "external"
    / "raw"
    / "materials_project"
    / "expanded_20261225"
)

# 本地 MP Summary Arrow/Parquet 数据目录。
DEFAULT_SUMMARY_PARQUET_DIR = Path(
    "/root/mp_datasets/build/collections/summary"
)

DEFAULT_COLLECTIONS = [
    "summary",
    "thermo",
    "elasticity",
    "dielectric",
    "piezoelectric",
    "magnetism",
    "oxidation_states",
    "phonon",
    "eos",
    "insertion_electrodes",
    "conversion_electrodes",
    "surface_properties",
    "absorption",
    "xas",
    "alloys",
    "substrates",
    "grain_boundaries",
    "robocrys",
    "synthesis",
    "bonds",
    "chemenv",
    "provenance",
    "similarity",
]

HEAVY_COLLECTIONS = [
    "tasks",
    "electronic_structure",
]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            digest.update(block)

    return digest.hexdigest()


def save_manifest(path, manifest):
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    tmp.replace(path)


def to_jsonable(obj):
    """兼容不同 mp-api / emmet 文档对象。"""

    if hasattr(obj, "model_dump"):
        return obj.model_dump(
            mode="json",
            exclude_none=False,
        )

    if hasattr(obj, "dict"):
        return obj.dict()

    if hasattr(obj, "as_dict"):
        return obj.as_dict()

    return obj


def convert_arrow_value(value, arrow_type, field_name):
    """
    根据 Arrow Schema 递归转换数据。

    Map:
        list[tuple] -> dict

    Struct:
        dict -> dict

    List:
        list -> list

    其他类型保持 PyArrow to_pylist() 返回值。
    """

    import pyarrow as pa

    if value is None:
        return None


    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            return None
        return value

    # Python datetime/date -> ISO 8601 string
    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if pa.types.is_map(arrow_type):
        result = {}

        for key, item in value:
            if key in result:
                raise ValueError(
                    f"Duplicate Map key detected: "
                    f"field={field_name}, key={key!r}"
                )

            result[key] = convert_arrow_value(
                item,
                arrow_type.item_type,
                field_name,
            )

        return result

    if pa.types.is_struct(arrow_type):
        result = {}

        for field in arrow_type:
            result[field.name] = convert_arrow_value(
                value.get(field.name),
                field.type,
                f"{field_name}.{field.name}",
            )

        return result

    if (
        pa.types.is_list(arrow_type)
        or pa.types.is_large_list(arrow_type)
        or pa.types.is_fixed_size_list(arrow_type)
    ):
        return [
            convert_arrow_value(
                item,
                arrow_type.value_type,
                field_name,
            )
            for item in value
        ]

    return value


def convert_summary_parquet(
    parquet_dir,
    output_dir,
    batch_size,
    force=False,
):
    """
    从本地 Parquet 分批转换 Summary 为 JSONL。

    不请求 MP API。
    不修改 Parquet 源文件。
    """

    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet_dir = parquet_dir.resolve()
    output_dir = output_dir / "summary"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "summary.jsonl"
    temp_file = output_dir / "summary.jsonl.converting.tmp"
    manifest_file = output_dir / "conversion_manifest.json"

    parquet_files = sorted(parquet_dir.rglob("*.parquet"))

    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files found: {parquet_dir}"
        )

    if output_file.exists() and not force:
        print("[SKIP] Summary JSONL already exists")

        return {
            "name": "summary",
            "status": "skipped_existing",
            "source": str(parquet_dir),
            "file": str(output_file),
            "records": None,
            "sha256": sha256_file(output_file),
        }

    # 不覆盖之前中断留下的临时文件。
    if temp_file.exists():
        raise FileExistsError(
            f"Interrupted conversion file exists: {temp_file}\n"
            "Please inspect it manually or choose another output directory."
        )

    parquet_metadata = []
    total_expected_rows = 0
    map_fields = None
    schema_string = None

    # 先检查所有输入文件的 Schema。
    for parquet_path in parquet_files:
        pf = pq.ParquetFile(parquet_path)
        schema = pf.schema_arrow

        current_map_fields = [
            field.name
            for field in schema
            if pa.types.is_map(field.type)
        ]

        if map_fields is None:
            map_fields = current_map_fields
            schema_string = str(schema)
        elif current_map_fields != map_fields:
            raise ValueError(
                "Map fields differ between Parquet files. "
                "Please inspect source schemas before conversion."
            )

        rows = pf.metadata.num_rows
        total_expected_rows += rows

        parquet_metadata.append({
            "file": str(parquet_path),
            "rows": rows,
            "size_bytes": parquet_path.stat().st_size,
            "sha256": sha256_file(parquet_path),
        })

    print("\n[SUMMARY PARQUET CONVERSION]")
    print("Source:", parquet_dir)
    print("Parquet files:", len(parquet_files))
    print("Expected rows:", total_expected_rows)
    print("Map fields:", map_fields)
    print("Output:", output_file)

    written = 0
    started = time.time()

    try:
        with open(
            temp_file,
            "x",
            encoding="utf-8",
        ) as out:

            for parquet_path in parquet_files:
                pf = pq.ParquetFile(parquet_path)
                schema = pf.schema_arrow

                print(
                    f"\n[READ] {parquet_path.name} "
                    f"({pf.metadata.num_rows} rows)"
                )

                for batch_index, batch in enumerate(
                    pf.iter_batches(batch_size=batch_size),
                    start=1,
                ):
                    records = batch.to_pylist()

                    for record in records:
                        converted = {}

                        for field in schema:
                            name = field.name

                            converted[name] = convert_arrow_value(
                                record.get(name),
                                field.type,
                                name,
                            )

                        out.write(
                            json.dumps(
                                converted,
                                ensure_ascii=False,
                                allow_nan=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )

                        written += 1

                    if batch_index % 10 == 0:
                        out.flush()

                        print(
                            f"       written: "
                            f"{written}/{total_expected_rows}",
                            flush=True,
                        )

            out.flush()
            os.fsync(out.fileno())

        if written != total_expected_rows:
            raise RuntimeError(
                f"Row count mismatch: "
                f"expected={total_expected_rows}, "
                f"written={written}"
            )

        print("\n[VERIFY] Parsing JSONL...")

        verified = 0

        with open(temp_file, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                try:
                    json.loads(line)
                except Exception as exc:
                    raise ValueError(
                        f"Invalid JSON at line {line_no}: {exc}"
                    ) from exc

                verified += 1

        if verified != total_expected_rows:
            raise RuntimeError(
                f"JSON verification mismatch: "
                f"expected={total_expected_rows}, "
                f"verified={verified}"
            )

        output_sha256 = sha256_file(temp_file)
        output_size = temp_file.stat().st_size

        # 原子发布正式文件。
        # --force 时替换旧文件，但只有新文件完成校验后才执行。
        os.replace(temp_file, output_file)

        elapsed = round(time.time() - started, 2)

        conversion_manifest = {
            "dataset": "Materials Project Summary",
            "dataset_type": "raw_external_data",
            "source_type": "local_parquet",
            "source_files": parquet_metadata,
            "source_rows": total_expected_rows,
            "output_file": str(output_file),
            "output_rows": written,
            "output_size_bytes": output_size,
            "output_sha256": output_sha256,
            "map_fields": map_fields,
            "schema": schema_string,
            "batch_size": batch_size,
            "verified_json_lines": verified,
            "elapsed_seconds": elapsed,
            "converted_at": utc_now(),
            "conversion_status": "completed",
            "safety": {
                "training_performed": False,
                "training_onboarded": False,
                "matcurvs_train_modified": False,
                "matcurvs_validation_modified": False,
                "matcurvs_locked_holdout_modified": False,
                "deduplication_performed": False,
                "outlier_filtering_performed": False,
            },
        }

        save_manifest(
            manifest_file,
            conversion_manifest,
        )

        print("\n[DONE] Summary conversion completed")
        print("Records:", written)
        print("Size:", output_size)
        print("SHA256:", output_sha256)
        print("Elapsed:", elapsed, "seconds")
        print("Manifest:", manifest_file)

        return {
            "name": "summary",
            "status": "success",
            "source_type": "local_parquet",
            "source": str(parquet_dir),
            "file": str(output_file),
            "records": written,
            "size_bytes": output_size,
            "sha256": output_sha256,
            "elapsed_seconds": elapsed,
            "map_fields": map_fields,
        }

    except BaseException:
        print(
            "\n[INTERRUPTED/FAILED] Summary conversion stopped.\n"
            f"Temporary file preserved: {temp_file}"
        )
        raise


def resolve_endpoint(mpr, name):
    endpoint = getattr(mpr.materials, name, None)

    if endpoint is None:
        return None

    if not callable(getattr(endpoint, "search", None)):
        return None

    return endpoint


def download_collection(
    mpr,
    name,
    output_dir,
    chunk_size,
    force,
):
    output_file = output_dir / f"{name}.jsonl"
    temp_file = output_dir / f"{name}.jsonl.tmp"

    if output_file.exists() and not force:
        print(f"[SKIP] {name}: 文件已存在")

        return {
            "name": name,
            "status": "skipped_existing",
            "file": str(output_file),
            "records": None,
            "sha256": sha256_file(output_file),
        }

    endpoint = resolve_endpoint(mpr, name)

    if endpoint is None:
        print(f"[UNAVAILABLE] materials.{name}")

        return {
            "name": name,
            "status": "endpoint_unavailable",
        }

    print(f"\n[START] materials.{name}")
    print(f"       output: {output_file}")

    started = time.time()

    try:
        docs = endpoint.search(
            num_chunks=None,
            chunk_size=chunk_size,
        )

        count = 0

        with open(temp_file, "w", encoding="utf-8") as f:
            for doc in docs:
                record = to_jsonable(doc)

                f.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        default=str,
                    )
                    + "\n"
                )

                count += 1

                if count % 5000 == 0:
                    print(f"       written: {count}")

            f.flush()
            os.fsync(f.fileno())

        os.replace(temp_file, output_file)

        digest = sha256_file(output_file)
        elapsed = round(time.time() - started, 2)

        print(
            f"[DONE] {name}: "
            f"{count} records, "
            f"{elapsed}s, "
            f"sha256={digest}"
        )

        return {
            "name": name,
            "status": "success",
            "source_type": "mp_api",
            "file": str(output_file),
            "records": count,
            "size_bytes": output_file.stat().st_size,
            "sha256": digest,
            "elapsed_seconds": elapsed,
        }

    except Exception as exc:
        # 不删除临时文件，保留现场供排查。
        print(f"[FAILED] {name}: {repr(exc)}")

        return {
            "name": name,
            "status": "failed",
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "temp_file": str(temp_file),
        }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--summary-parquet-dir",
        type=Path,
        default=DEFAULT_SUMMARY_PARQUET_DIR,
        help="本地 Summary Parquet 目录",
    )

    parser.add_argument(
        "--collections",
        type=str,
        default="default",
        help="default / all / 逗号分隔的 endpoint 名称",
    )

    parser.add_argument(
        "--include-heavy",
        action="store_true",
        help="额外尝试 tasks、electronic_structure",
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="Summary Parquet 转换批次大小",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="覆盖已经生成的 endpoint 文件",
    )

    parser.add_argument(
        "--pause",
        type=float,
        default=2.0,
        help="endpoint 之间的等待秒数",
    )

    args = parser.parse_args()

    if args.chunk_size < 1:
        raise ValueError("--chunk-size 必须大于 0")

    if args.batch_size < 1:
        raise ValueError("--batch-size 必须大于 0")

    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_file = output_dir / "download_manifest_expanded.json"

    if args.collections == "default":
        collections = list(DEFAULT_COLLECTIONS)

    elif args.collections == "all":
        collections = (
            list(DEFAULT_COLLECTIONS)
            + list(HEAVY_COLLECTIONS)
        )

    else:
        collections = [
            x.strip()
            for x in args.collections.split(",")
            if x.strip()
        ]

    if args.include_heavy:
        collections.extend(HEAVY_COLLECTIONS)

    collections = list(dict.fromkeys(collections))

    manifest = {
        "dataset": "Materials Project",
        "dataset_type": "raw_external_data",
        "created_at": utc_now(),
        "output_dir": str(output_dir),
        "summary_parquet_dir": str(
            args.summary_parquet_dir.resolve()
        ),
        "mp_api_version": None,
        "database_version": None,
        "chunk_size": args.chunk_size,
        "summary_batch_size": args.batch_size,
        "collections": {},
        "safety": {
            "training_performed": False,
            "training_onboarded": False,
            "matcurvs_train_modified": False,
            "matcurvs_validation_modified": False,
            "matcurvs_locked_holdout_modified": False,
            "deduplication_performed": False,
            "outlier_filtering_performed": False,
        },
    }

    try:
        import mp_api

        manifest["mp_api_version"] = getattr(
            mp_api,
            "__version__",
            "unknown",
        )
    except Exception:
        pass

    print("=" * 72)
    print("Materials Project Expanded Downloader")
    print("=" * 72)
    print("Output:", output_dir)
    print("Collections:", collections)
    print("Chunk size:", args.chunk_size)
    print("Summary batch size:", args.batch_size)
    print("Summary Parquet:", args.summary_parquet_dir)
    print("Force:", args.force)

    # Summary 本地 Parquet 转换不需要 MP API Key。
    summary_uses_parquet = (
        "summary" in collections
        and args.summary_parquet_dir.exists()
        and any(args.summary_parquet_dir.rglob("*.parquet"))
    )

    remaining_collections = list(collections)

    if summary_uses_parquet:
        print("\n[INFO] Local Summary Parquet detected.")
        print("[INFO] Skip Summary MP API query.")

        try:
            result = convert_summary_parquet(
                parquet_dir=args.summary_parquet_dir,
                output_dir=output_dir,
                batch_size=args.batch_size,
                force=args.force,
            )
        except Exception as exc:
            result = {
                "name": "summary",
                "status": "failed",
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }

        manifest["collections"]["summary"] = result
        manifest["updated_at"] = utc_now()
        save_manifest(manifest_file, manifest)

        remaining_collections.remove("summary")

    # 如果没有本地 Parquet，则 Summary 和其他 endpoint 走 API。
    if remaining_collections:
        api_key = os.getenv("MP_API_KEY")

        if not api_key:
            print(
                "\n[ERROR] 其他 endpoint 需要 MP_API_KEY。\n"
                "请先设置环境变量，或只运行本地 Summary 转换。"
            )

            manifest["finished_at"] = utc_now()
            save_manifest(manifest_file, manifest)
            sys.exit(1)

        try:
            import mp_api

            manifest["mp_api_version"] = getattr(
                mp_api,
                "__version__",
                "unknown",
            )
        except Exception:
            pass

        with MPRester(
            api_key,
            monty_decode=False,
            use_document_model=False,
        ) as mpr:

            try:
                manifest["database_version"] = (
                    mpr.db_version
                )
            except Exception as exc:
                print(
                    "[WARN] 无法获取数据库版本:",
                    repr(exc),
                )

            for index, name in enumerate(
                remaining_collections,
                start=1,
            ):
                print(
                    f"\n[{index}/{len(remaining_collections)}]"
                )

                result = download_collection(
                    mpr=mpr,
                    name=name,
                    output_dir=output_dir,
                    chunk_size=args.chunk_size,
                    force=args.force,
                )

                manifest["collections"][name] = result
                manifest["updated_at"] = utc_now()

                save_manifest(manifest_file, manifest)

                if index < len(remaining_collections):
                    time.sleep(max(0, args.pause))

    success = sum(
        1
        for x in manifest["collections"].values()
        if x.get("status") == "success"
    )

    skipped = sum(
        1
        for x in manifest["collections"].values()
        if x.get("status") == "skipped_existing"
    )

    failed = sum(
        1
        for x in manifest["collections"].values()
        if x.get("status") == "failed"
    )

    unavailable = sum(
        1
        for x in manifest["collections"].values()
        if x.get("status") == "endpoint_unavailable"
    )

    manifest["finished_at"] = utc_now()
    save_manifest(manifest_file, manifest)

    print("\n" + "=" * 72)
    print("任务结束")
    print("=" * 72)
    print("Success:", success)
    print("Skipped:", skipped)
    print("Failed:", failed)
    print("Unavailable:", unavailable)
    print("Manifest:", manifest_file)

    if failed or unavailable:
        sys.exit(2)


if __name__ == "__main__":
    main()

