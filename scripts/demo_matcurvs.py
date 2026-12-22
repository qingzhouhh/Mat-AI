"""演示：用本地 matcurvs 测试集展示曲线提取工具和 Agent 串联。

两种模式：
  python scripts/demo_matcurvs.py                 # 直接调工具（不依赖本地 LLM）
  python scripts/demo_matcurvs.py --agent --limit 1   # 走完整 Agent（需先启动 llama-server）

报告默认写入 eval/matcurvs_demo_report.json。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_servers.matcurvs_tool import extract_curves  # noqa: E402

IMAGE_DIRS = [
    ROOT / "data" / "datasets" / "matcurvs" / "test",
    ROOT / "matcurvs" / "test",
]


def find_images(limit: int, explicit: str | None = None) -> list[Path]:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise SystemExit(f"图片不存在: {p}")
        return [p]
    for folder in IMAGE_DIRS:
        if folder.exists():
            found = sorted(folder.glob("*.jpg"))[:limit]
            if found:
                return found
    raise SystemExit("未找到测试图片；已查 " + " / ".join(str(p) for p in IMAGE_DIRS))


def compact(result: dict[str, Any]) -> dict[str, Any]:
    data = result.get("result", {})
    return {
        "image": result.get("params", {}).get("image_path"),
        "status": result.get("status"),
        "source": result.get("source"),
        "attempts": result.get("attempts"),
        "n_curves": data.get("n_curves"),
        "fallback_used": data.get("fallback_used", False),
        "fallback_tool": data.get("fallback_tool"),
        "matcurvs_error": data.get("matcurvs_error"),
        "calibration": data.get("calibration"),
        "caveat": result.get("caveat"),
    }


def run_direct(images: list[Path]) -> list[dict[str, Any]]:
    results = []
    for img in images:
        raw = extract_curves(str(img))
        item = compact(raw)
        item["raw"] = raw
        results.append(item)
        print(json.dumps(item, ensure_ascii=False))
    return results


def run_agent(images: list[Path]) -> list[dict[str, Any]]:
    try:
        from scripts.demo_cli import build_agent
    except Exception as exc:
        raise SystemExit(f"无法导入 demo_cli.build_agent: {exc}")

    agent = build_agent()
    results = []
    for img in images:
        q = f"请提取这张图的曲线坐标并说明有几条曲线：{img}"
        out = agent.run(q)
        item = {
            "image": str(img),
            "answer": out.get("answer"),
            "tools": [e.get("tool") for e in out.get("evidence", [])],
            "verification": out.get("verification"),
            "trace": out.get("trace"),
        }
        results.append(item)
        print(json.dumps({k: v for k, v in item.items() if k != "trace"}, ensure_ascii=False))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="MatCurvs 曲线提取工具 / Agent 演示")
    ap.add_argument("--image", help="单张图片路径；不传则自动找测试集")
    ap.add_argument("--limit", type=int, default=3, help="自动模式下演示几张，默认 3")
    ap.add_argument("--agent", action="store_true", help="走完整 Agent（需启动 llama-server）")
    ap.add_argument("--out", default=str(ROOT / "eval" / "matcurvs_demo_report.json"))
    args = ap.parse_args()

    images = find_images(args.limit, args.image)
    print(f"找到 {len(images)} 张演示图片，模式={'agent' if args.agent else 'direct'}")

    results = run_agent(images) if args.agent else run_direct(images)
    report = {"mode": "agent" if args.agent else "direct", "count": len(results), "results": results}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已写入: {out}")


if __name__ == "__main__":
    main()
