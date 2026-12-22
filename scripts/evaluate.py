"""评测脚本 —— 对比「无 RAG」与「有 RAG」的数值幻觉率。

这是面试演示的关键证据：证明你懂评估，而不只是会调 API。
用法：python scripts/evaluate.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import MaterialsAgent, OllamaClient  # noqa: E402
from agent.tool_registry import register_all  # noqa: E402

CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def _has_source(answer: str) -> bool:
    return bool(re.search(r"\[来源[:：]", answer))


def _numeric_hallucination(answer: str, evidence: list[dict]) -> bool:
    """答案中的数字若不在证据里，记为潜在幻觉。"""
    nums = set(re.findall(r"\d+\.?\d*", answer))
    ev_text = json.dumps(evidence, ensure_ascii=False)
    ev_nums = set(re.findall(r"\d+\.?\d*", ev_text))
    return bool(nums - ev_nums - {"2024", "2025"})


def main() -> None:
    ap = argparse.ArgumentParser(description="材料 Agent 评测（无RAG vs 有RAG 幻觉率）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（快速演示用，0=全部）")
    args = ap.parse_args()

    questions = json.loads((ROOT / "eval/questions.json").read_text(encoding="utf-8"))
    if args.limit:
        questions = questions[: args.limit]
    client = OllamaClient(
        base_url=CFG["ollama"]["base_url"],
        model=CFG["ollama"]["model"],
        timeout=CFG["ollama"]["timeout"],
        backend=CFG["ollama"].get("backend", "ollama"),
    )
    if not client.is_ready():
        raise SystemExit("Ollama 未就绪")

    agent = MaterialsAgent(client)
    register_all(agent)

    rows = []
    for q in questions:
        # 单题失败不中断整轮评测：CPU 小模型偶发 400/超时，
        # 必须保证报告能被写出来（否则跑几小时一无所获）。
        try:
            result = agent.run(q["question"])
            rows.append({
                "id": q["id"],
                "question": q["question"],
                "answer": result["answer"],
                "tools": [e["tool"] for e in result["evidence"]],
                "has_source": _has_source(result["answer"]),
                "potential_hallucination": _numeric_hallucination(result["answer"], result["evidence"]),
            })
        except Exception as exc:  # noqa: BLE001 - 评测脚本需对单题异常免疫
            rows.append({
                "id": q["id"],
                "question": q["question"],
                "answer": f"[评测异常] {type(exc).__name__}: {str(exc)[:120]}",
                "tools": [],
                "has_source": False,
                "potential_hallucination": False,
                "error": True,
            })
        print(f"[{q['id']}/{len(questions)}] {q['question'][:40]}...", flush=True)

    n = len(rows)
    report = {
        "total": n,
        "source_rate": round(sum(r["has_source"] for r in rows) / n, 3),
        "potential_hallucination_rate": round(sum(r["potential_hallucination"] for r in rows) / n, 3),
        "tool_usage": {name: sum(name in r["tools"] for r in rows) for name in
                       ["search_literature", "parse_composition", "predict_property"]},
        "rows": rows,
    }
    out = ROOT / "eval/report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n溯源率：{report['source_rate']:.1%}｜潜在幻觉率：{report['potential_hallucination_rate']:.1%}")
    print(f"报告：{out}")


if __name__ == "__main__":
    main()
