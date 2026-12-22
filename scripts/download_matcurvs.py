#!/usr/bin/env python3
"""下载 gated 数据集 yinliang22/matcurvs（走 hf-mirror 镜像，需 HF token）。

用法：
  python scripts/download_matcurvs.py --token hf_xxx --include l1 l2   # 演示/agent 用，约 42MB
  python scripts/download_matcurvs.py --token hf_xxx                    # 全量，约 1.28GB

也可设环境变量 HF_TOKEN / MATCURVS_HF_TOKEN 代替 --token。
token 只用于 HTTP 请求头，不会写入任何本地文件。
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

REPO = "yinliang22/matcurvs"
BASE = "https://hf-mirror.com"
TREE_API = f"{BASE}/api/datasets/{REPO}/tree/main"
RESOLVE = f"{BASE}/datasets/{REPO}/resolve/main"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "datasets" / "matcurvs"


def fetch_tree(session: requests.Session):
    items, cursor = [], None
    while True:
        params = {"recursive": "true", "limit": "1000"}
        if cursor:
            params["cursor"] = cursor
        r = session.get(TREE_API, params=params, timeout=30)
        r.raise_for_status()
        page = r.json()
        items.extend(page)
        link = r.headers.get("Link", "")
        m = re.search(r"[?&]cursor=([^&>]+)[^>]*>\s*;\s*rel=\"next\"", link)
        cursor = m.group(1) if m else None
        if not cursor:
            break
    return [x for x in items if x.get("type") == "file"]


def download_one(item: dict, token: str, retries: int = 4):
    rel = item["path"]
    size = item.get("size", 0)
    dest = OUT / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        return "skip", rel, 0, "already exists"

    for attempt in range(retries):
        headers = {"Authorization": f"Bearer {token}"}
        pos = dest.stat().st_size if dest.exists() else 0
        if 0 < pos < size:
            headers["Range"] = f"bytes={pos}-"
        try:
            with requests.get(
                f"{RESOLVE}/{rel}", headers=headers, stream=True,
                timeout=(10, 120),
            ) as r:
                if r.status_code in (401, 403):
                    return "denied", rel, 0, f"HTTP {r.status_code}: {r.text[:120]}"
                if r.status_code == 416:
                    headers.pop("Range", None)
                    dest.unlink(missing_ok=True)
                    continue
                r.raise_for_status()
                mode = "ab" if pos and r.status_code == 206 else "wb"
                if mode == "wb":
                    pos = 0
                with open(dest, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        if chunk:
                            f.write(chunk)
            got = dest.stat().st_size
            if got == size:
                return "ok", rel, got, ""
            raise IOError(f"size mismatch: got {got}, expected {size}")
        except Exception as exc:
            if attempt == retries - 1:
                return "fail", rel, 0, str(exc)
            time.sleep(2 ** attempt)
    return "fail", rel, 0, "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN")
                    or os.environ.get("MATCURVS_HF_TOKEN"))
    ap.add_argument("--include", nargs="*", default=None,
                    help="只下载指定前缀，如 l1 l2；省略则全量")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if not args.token:
        sys.exit("缺少 HF token：用 --token 传入，或设置 HF_TOKEN 环境变量")

    session = requests.Session()
    print("获取文件清单（分页）...")
    files = fetch_tree(session)
    if args.include:
        files = [f for f in files
                 if any(f["path"].startswith(p) for p in args.include)]
    total = sum(f.get("size", 0) for f in files)
    print(f"待下载 {len(files)} 文件，共 {total / 1024**2:.1f} MB -> {OUT}")
    if not files:
        return

    stats = {"ok": 0, "skip": 0, "denied": 0, "fail": 0}
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_one, f, args.token) for f in files]
        for i, fut in enumerate(as_completed(futures), 1):
            status, rel, nbytes, msg = fut.result()
            stats[status] += 1
            if status != "skip":
                print(f"[{i}/{len(files)}] {status:6} {rel}")
            if status in ("fail", "denied"):
                errors.append((rel, msg))

    print("\n完成:", json.dumps(stats, ensure_ascii=False))
    if errors:
        print("失败明细（前 20 条）:")
        for rel, msg in errors[:20]:
            print(f"  {rel}: {msg}")
        sys.exit(1)


if __name__ == "__main__":
    main()
