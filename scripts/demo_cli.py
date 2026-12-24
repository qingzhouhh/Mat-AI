"""Local Mat-AI Agent CLI with one-shot and interactive modes.

Examples:
  python scripts/demo_cli.py
  python scripts/demo_cli.py --question "NaCl是什么" --json
  python scripts/demo_cli.py --question "分析这个Rietveld图" \
    --image data/uploads/web-chat-user/example.jpg --answer-mode knowledge
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import MaterialsAgent, build_chat_provider  # noqa: E402
from agent.runtime_contract import load_env_file  # noqa: E402
from agent.tool_registry import register_all  # noqa: E402

CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def load_runtime_environment() -> None:
    """Load the same non-secret file used by local services without overriding shell values."""
    configured = str(os.environ.get("MATERIAL_AGENT_ENV_FILE", "")).strip()
    env_file = (
        Path(configured).expanduser()
        if configured
        else ROOT / "data/runtime/security.env"
    )
    if not env_file.is_file():
        return
    for key, value in load_env_file(env_file).items():
        os.environ.setdefault(key, value)


def build_agent() -> MaterialsAgent:
    load_runtime_environment()
    client = build_chat_provider(CFG)
    if not client.is_ready():
        raise SystemExit(
            "LLM provider is not ready. Check llama-server/Ollama."
        )
    agent = MaterialsAgent(client)
    register_all(agent)
    return agent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default="")
    parser.add_argument("--attachment")
    parser.add_argument("--image")
    parser.add_argument("--pdf")
    parser.add_argument(
        "--answer-mode",
        choices=("auto", "deterministic", "knowledge"),
        default="auto",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--show-trace", action="store_true")
    args = parser.parse_args()
    agent = build_agent()
    attachment = args.attachment or args.image or args.pdf
    if attachment:
        attachment = str(Path(attachment).expanduser().resolve())
    if args.question or attachment:
        prompt = args.question or "请分析上传的附件。"
        if attachment:
            prompt += f"\n附件路径：{attachment}"
        result = agent.run(
            prompt,
            answer_mode=args.answer_mode,
        )
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(result["answer"])
            print(
                "\n工具："
                + ", ".join(
                    item["tool"] for item in result.get("evidence", [])
                )
            )
            print(f"验证：{result.get('verification')}")
            if args.show_trace:
                print(
                    "Trace："
                    + json.dumps(
                        result.get("trace"),
                        ensure_ascii=False,
                        indent=2,
                    )
                )
        return
    print("=" * 60)
    print(
        f"Mat-AI Agent · Provider={agent.client.backend} · "
        f"模型={agent.client.model}"
    )
    print("输入问题回车；输入 quit 退出")
    print("=" * 60)
    while True:
        try:
            q = input("\n[你] ").strip()
        except EOFError:
            break
        if q.lower() in {"quit", "exit", "q"}:
            break
        if not q:
            continue
        result = agent.run(q, answer_mode=args.answer_mode)
        print(f"\n[Agent] {result['answer']}")
        if result["evidence"]:
            print(f"\n  工具调用：{[e['tool'] for e in result['evidence']]}")
            print(f"  溯源校验：{result['verification']}")
        if args.show_trace:
            print(
                "  推理轨迹："
                + json.dumps(result["trace"], ensure_ascii=False)[:1200]
            )


if __name__ == "__main__":
    main()
