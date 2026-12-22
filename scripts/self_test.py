"""不依赖 Ollama 的自测：验证三个 MCP 工具的纯函数行为。

用法：python scripts/self_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_servers.literature import search_literature  # noqa: E402
from mcp_servers.property import predict_property  # noqa: E402
from mcp_servers.structure import parse_composition  # noqa: E402

passed = failed = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global passed, failed
    if cond:
        passed += 1
        print(f"  PASS {name}")
    else:
        failed += 1
        print(f"  FAIL {name} {detail}")


def main() -> None:
    print("== structure ==")
    r = parse_composition("SiO2")
    check("SiO2 元素", r.get("elements") == ["Si", "O"], str(r))
    check("SiO2 摩尔质量≈60.084", abs(r.get("molar_mass_g_mol", 0) - 60.084) < 0.01, str(r))
    check("SiO2 氧质量分数≈0.532", abs(r["mass_fractions"]["O"] - 0.5324) < 0.01, str(r))
    check("未知元素报错", parse_composition("Xx2")["status"] == "error")

    print("== property (真实模型 + 防幻觉) ==")
    p = predict_property("SiO2", "band_gap")
    check("带隙模型已训练", p["status"] == "ok", str(p)[:200])
    check("返回预测数值", isinstance(p.get("value"), (int, float)), str(p)[:200])
    check("带测试集指标", p.get("test_r2") is not None, str(p)[:200])
    check("带来源与误差说明", p.get("source") and p.get("caveat"), str(p)[:200])
    # 未训练的目标仍须明确返回 not_trated，不能编造（防幻觉底线）
    p2 = predict_property("SiO2", "nonexistent_target")
    check("未训练目标返回 not_trained", p2["status"] == "not_trained", str(p2)[:200])
    check("未训练时 value 为 None", p2["value"] is None, str(p2)[:200])

    print("== literature ==")
    idx = ROOT / "data/index.json"
    if idx.exists():
        lit = search_literature("钙钛矿 太阳能电池", top_k=2)
        check("检索返回 results", "results" in lit)
        check("结果带 source", all("source" in r for r in lit["results"]))
    else:
        print("  SKIP 索引未建（先运行 build_index.py）")

    print(f"\n结果：{passed} passed, {failed} failed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
