"""阶段 2/3：干净文本 → QA 知识条目（规则夹 LLM 的混合抽取）。

职责边界（严格单一）：
  - 只做"文本 → 知识条目"的语义抽取
  - 不做 PDF 解析（由 pdf_to_text.py 负责）、不建索引（由 build_index.py 负责）
  - 输出 .md 到 data/literature/knowledge/，格式严格兼容 build_index.py 的 "## 问：" 切分

三明治架构（规则夹 LLM）：
  前规则：按标题/段落分块、过滤公式丢弃标记、控制单块长度
  LLM  ：从每个块抽 1-3 个 QA（few-shot，JSON 输出）
  后规则：格式校验、来源标注（含页码）、去重、丢弃空/超短条目

为什么不用纯 LLM：
  - 纯 LLM 对长文本会格式漂移、漏来源
  - 纯规则覆盖不了学术文本的多样句式
  规则负责确定性部分，LLM 只做语义抽取，各自扬长避短。

用法：
  python scripts/extract_knowledge.py                # 默认：规则+LLM
  python scripts/extract_knowledge.py --rule-only    # 仅规则（快，无模型依赖，用于测试）
  python scripts/extract_knowledge.py --limit 3      # 只处理前3篇（冒烟测试）
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SRC_DIR = ROOT / "data/literature/raw_text"
OUT_DIR = ROOT / "data/literature/knowledge"

# 每个 LLM 输入块的最大字符数（4B 上下文有限，分块抽取更稳）
CHUNK_SIZE = 2200
CHUNK_OVERLAP = 200
MAX_QA_PER_CHUNK = 2

# 规则兜底：从"定义句"直接造 QA（无需 LLM，用于 --rule-only 和 LLM 失败降级）
DEFINE_RE = re.compile(
    r"([A-Z][A-Za-z0-9\- ]{2,40}?)\s+(?:is|are|refers to|means)\s+(.{40,300}?)(?:[.!?]\s|$)",
    re.M,
)


def load_config_llm():
    """复用项目现有 LLM 客户端（模型/地址都从 config.json 读）。"""
    from agent.ollama import OllamaClient

    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["ollama"]
    return OllamaClient(
        base_url=cfg["base_url"],
        model=cfg["model"],
        backend=cfg["backend"],
        timeout=cfg.get("timeout", 300),
    )


def parse_footer(header: str) -> tuple[str, str, str]:
    """从 raw_text 头部解析出 文件名/来源/页数。"""
    name = re.search(r"# 原始文本：(.*)", header)
    src = re.search(r"# 来源：(.*)", header)
    return (
        name.group(1).strip() if name else "unknown",
        src.group(1).strip() if src else "unknown",
        "",
    )


def chunks_of(text: str) -> list[tuple[str, str]]:
    """前规则分块：返回 [(块文本, 页码标记), ...]。"""
    # 按 [p.N] 切段，保留页码
    parts = re.split(r"(?=\[p\.\d+\])", text)
    chunks: list[tuple[str, str]] = []
    buf, cur_page = "", "p.?"
    for part in parts:
        pm = re.match(r"\[p\.(\d+)\]", part)
        page = f"p.{pm.group(1)}" if pm else cur_page
        if pm:
            cur_page = page
        # 丢弃公式/图表丢失标记行
        clean = "\n".join(
            ln for ln in part.splitlines()
            if "[公式/图表-文本丢失]" not in ln and len(ln.strip()) > 3
        )
        buf += clean + "\n"
        if len(buf) >= CHUNK_SIZE:
            chunks.append((buf[:CHUNK_SIZE], cur_page))
            buf = buf[CHUNK_SIZE - CHUNK_OVERLAP:]
    if len(buf.strip()) > 100:
        chunks.append((buf, cur_page))
    return chunks


LLM_PROMPT = """你是材料科学知识抽取助手。从下面的论文片段中抽取最多{n}个问答对。

要求：
1. 只抽片段中明确写到的内容，不要推断、不要编造
2. 问题用中文，简短清晰；答案用中文，1-3句话
3. 答案必须能在片段中找到依据（保留关键数值和术语）
4. 以 JSON 数组输出，格式：[{{"q":"问题","a":"答案"}}]
5. 若片段无实质知识（纯公式/图表/致谢），输出 []

论文片段：
{chunk}

输出（仅 JSON，不要其他文字）："""


def llm_extract(client, chunk: str) -> list[dict[str, str]]:
    """LLM 语义抽取：few-shot + JSON 输出，失败返回空列表（降级给规则）。"""
    prompt = LLM_PROMPT.format(n=MAX_QA_PER_CHUNK, chunk=chunk)
    try:
        answer = client.chat(
            [{"role": "user", "content": prompt}],
            temperature=0.1,
            json_mode=True,
            max_tokens=512,
        )
        # 容错解析：模型可能带 ```json ``` 包裹
        cleaned = re.sub(r"^```(?:json)?|```$", "", answer.strip(), flags=re.M).strip()
        data = json.loads(cleaned)
        if isinstance(data, dict):
            data = data.get("qa") or data.get("results") or [data]
        out = []
        for item in data[:MAX_QA_PER_CHUNK]:
            if isinstance(item, dict) and item.get("q") and item.get("a"):
                out.append({"q": str(item["q"]).strip(), "a": str(item["a"]).strip()})
        return out
    except Exception:  # noqa: BLE001
        return []


def rule_extract(chunk: str) -> list[dict[str, str]]:
    """规则兜底：从英文定义句造 QA（简化版，覆盖有限但确定）。"""
    out = []
    for m in DEFINE_RE.finditer(chunk):
        term, definition = m.group(1).strip(), m.group(2).strip()
        if len(definition) < 40:
            continue
        out.append({
            "q": f"什么是{term}？",
            "a": definition[:300],
        })
        if len(out) >= MAX_QA_PER_CHUNK:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule-only", action="store_true", help="仅规则抽取（不调用 LLM）")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 篇（冒烟测试）")
    args = ap.parse_args()

    if not SRC_DIR.exists():
        print(f"找不到 {SRC_DIR}，请先运行 python scripts/pdf_to_text.py")
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    client = None if args.rule_only else load_config_llm()
    mode = "规则" if args.rule_only else "规则+LLM（Qwen3 /no_think）"
    print(f"阶段 2/3：知识抽取 [{mode}]")

    files = sorted(SRC_DIR.glob("*.txt"))
    if args.limit:
        files = files[: args.limit]

    total_qa = 0
    for src in files:
        text = src.read_text(encoding="utf-8")
        name, origin, _ = parse_footer(text[:400])
        body = text.split("\n\n", 1)[-1]  # 去掉头部注释
        all_qa: list[tuple[str, str, str]] = []  # (q, a, page)

        for chunk, page in chunks_of(body):
            pairs = [] if args.rule_only else llm_extract(client, chunk)
            if not pairs:
                pairs = rule_extract(chunk)  # 降级
            for p in pairs:
                all_qa.append((p["q"], p["a"], page))

        if not all_qa:
            print(f"  [跳过] {src.name}: 未抽出知识条目")
            continue

        # 后规则：去重 + 格式校验 + 来源标注
        lines = [
            f"# 论文知识条目：{name}",
            f"> 来源：本地论文 {origin}；抽取方式：{mode}",
            "> 说明：由 extract_knowledge.py 自动抽取，答案依据原文，页码见每条来源。\n",
        ]
        seen: set[str] = set()
        kept = 0
        for q, a, page in all_qa:
            key = q[:30]
            if key in seen or len(a) < 20:
                continue
            seen.add(key)
            lines.append(f"## 问：{q}\n\n答：{a}\n\n来源：{name}（{page}）\n")
            kept += 1
        out = OUT_DIR / src.with_suffix(".md").name
        out.write_text("\n".join(lines), encoding="utf-8")
        print(f"  {out.name}: {kept} 条问答")
        total_qa += kept

    if client:
        client.close()
    print(f"完成：共 {total_qa} 条 → {OUT_DIR}")
    print("下一步：python scripts/build_index.py")


if __name__ == "__main__":
    main()
