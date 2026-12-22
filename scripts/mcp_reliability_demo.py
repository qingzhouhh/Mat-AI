"""MCP 可靠性三件套演示：通讯 / 降级 / Max Try —— 面试现场可跑。

这不是单元测试，是"能当场展示给面试官看"的工程证据：
  ① 通讯：真·MCP stdio 启动独立 server 进程（非进程内函数调用）+ JSON-RPC 往返
  ② 降级：主路径失败 → lite 引擎 → OpenCV，三级链逐级退让但始终给可用证据
  ③ Max Try：工具连续失败时，重试次数被 max_tries 硬上限锁死 + 指数退避

用法：
    python scripts/mcp_reliability_demo.py              # 全部三项
    python scripts/mcp_reliability_demo.py --only comm  # 只跑一项：comm/degrade/retry
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def banner(n: int, title: str) -> None:
    print(f"\n{'=' * 62}\n  {n}. {title}\n{'=' * 62}")


# ---------------------------------------------------------------- ① 通讯
async def _comm_once(module: str, tool: str, args: dict) -> dict:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", f"mcp_servers.{module}"],
        cwd=str(ROOT),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()                     # MCP 握手
            tools = await session.list_tools()             # 工具发现
            result = await session.call_tool(tool, args)   # JSON-RPC 调用
            text = getattr(result.content[0], "text", "{}")
            return {"tools": [t.name for t in tools.tools], "data": json.loads(text)}


def demo_comm() -> None:
    banner(1, "通讯：MCP stdio 独立进程 + JSON-RPC 往返")
    print("客户端启动一个【独立 Python 进程】作为 MCP server，通过 stdin/stdout 传 JSON-RPC。")
    for module, tool, args in [
        ("structure", "parse_composition_tool", {"formula": "SiO2"}),
        ("literature", "search_literature_tool", {"query": "钙钛矿太阳能电池", "top_k": 1}),
    ]:
        t0 = time.time()
        out = asyncio.run(_comm_once(module, tool, args))
        dt = time.time() - t0
        print(f"\n  [{module}] 暴露工具: {out['tools']}")
        print(f"  [{module}] 调用 {tool} 耗时 {dt:.2f}s → 返回字段: {list(out['data'])[:6]}")
    print("\n  ✅ 要点：进程隔离——server 崩溃不会拖垮 Agent；换 server 脚本即可接入任意工具。")


# ---------------------------------------------------------------- ② 降级
def demo_degrade() -> None:
    banner(2, "降级：主路径不可用 → lite 引擎 → OpenCV（三级链）")
    from mcp_servers.matcurvs_tool import extract_curves

    imgs = sorted((ROOT / "data/datasets/matcurvs/test").glob("*.jpg"))
    if not imgs:
        alt = ROOT / "matcurvs/test"
        imgs = sorted(alt.glob("*.jpg")) if alt.exists() else []
    if not imgs:
        print("  ⚠️ 找不到测试图，跳过。请把 100 张测试图放到 data/datasets/matcurvs/test/")
        return

    # 主路径 MatCurvs 权重不在仓库 → 必然失败 → 触发降级链
    r = extract_curves(str(imgs[0]))
    d = r.get("result", {})
    print(f"  测试图: {imgs[0].name[:40]}...")
    print(f"  最终状态: {r['status']}  |  实际来源: {r['source']}  |  尝试次数: {r['attempts']}")
    print(f"  降级工具: {d.get('fallback_tool')}  |  曲线数: {d.get('n_curves')}  |  平均置信度: {d.get('mean_confidence')}")
    print(f"  caveat: {r.get('caveat', '')[:100]}")
    print("\n  ✅ 要点：主路径失败不中断——降级结果带 status/source/caveat 回灌给 LLM，")
    print("         LLM 知道'用了轻量引擎、无真实单位'，不会把像素坐标当真实坐标编造。")


# ---------------------------------------------------------------- ③ Max Try
def demo_retry() -> None:
    banner(3, "Max Try：连续失败被硬上限锁死 + 指数退避")
    from agent.core import MaterialsAgent

    agent = MaterialsAgent()
    agent.max_tries = 3
    agent.retry_backoff_sec = 0.05   # 演示时缩短等待，生产用 config 里的 1 秒

    calls = {"n": 0}

    def always_fail(**kwargs):
        calls["n"] += 1
        print(f"    第 {calls['n']} 次调用 → 抛异常（模拟工具临时故障）")
        raise RuntimeError("simulated_tool_failure")

    agent.register("flaky_tool", always_fail)
    t0 = time.time()
    result = agent._call_tool("flaky_tool", dummy=1)
    dt = time.time() - t0

    print(f"\n  配置 max_tries={agent.max_tries}, backoff={agent.retry_backoff_sec}s")
    print(f"  实际调用次数: {calls['n']}  |  总耗时: {dt:.2f}s")
    print(f"  最终返回: {result}")
    assert calls["n"] == agent.max_tries, "重试次数必须等于 max_tries"
    print("\n  ✅ 要点：失败被限制在 3 次内，不会死循环烧 token；退避间隔 1s/2s 给服务恢复窗口。")
    print("         注意：status=degraded 不重试——降级是可用结果，不是失败。")


def main() -> None:
    ap = argparse.ArgumentParser(description="MCP 可靠性三件套演示")
    ap.add_argument("--only", choices=["comm", "degrade", "retry"], help="只跑一项")
    a = ap.parse_args()
    print("MCP 可靠性演示 · 通讯 / 降级 / Max Try")
    print(f"项目根: {ROOT}")
    if a.only in (None, "comm"):
        demo_comm()
    if a.only in (None, "degrade"):
        demo_degrade()
    if a.only in (None, "retry"):
        demo_retry()
    print(f"\n{'=' * 62}\n演示结束。三项对应代码位置：")
    print("  通讯 → scripts/mcp_client_demo.py + mcp_servers/_compat.py")
    print("  降级 → mcp_servers/matcurvs_tool.py::_degrade")
    print("  Max Try → agent/core.py::_call_tool + config.json agent 段\n")


if __name__ == "__main__":
    main()
