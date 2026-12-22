"""纯 Python 混合检索器：TF-IDF + BM25，中文字符 n-gram。

设计目标（针对 8GB 内存 / CPU 推理场景）：
- 零外部模型、零 GPU、零额外常驻内存
- 可解释：每个命中都能看到关键词贡献，面试能讲清原理
- 比字符哈希余弦强得多：IDF 自动降权高频噪音词，BM25 处理词频饱和与长度归一化

索引格式（data/index.json）：
{
  "algorithm": "tfidf-bm25-v1",
  "chunks": [{"chunk_id":0,"source":"...","text":"...","tokens":{...}}],
  "df": {"钙钛矿": 12, ...},
  "avgdl": 256.3
}
tokens 是 {term: count} 的稀疏词频字典，比定长向量省 5-10 倍空间。
"""
from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

# 中文字符 uni-gram + bi-gram；英文/数字按连续串切分
_CJK = re.compile(r"[\u4e00-\u9fff]")
_WORD = re.compile(r"[a-zA-Z0-9]+")
_INDEX_CACHE: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()
_INDEX_CACHE_LOCK = threading.RLock()
_INDEX_CACHE_MAX_ITEMS = 4
_RESULT_METADATA_KEYS = (
    "title", "authors", "year", "journal", "doi", "section", "page",
    "abstract", "keywords", "source_document",
)


def load_index_cached(index_file: str | Path) -> dict[str, Any]:
    """Read the large JSON index once per file version."""
    path = Path(index_file)
    stat = path.stat()
    key = (str(path.resolve()), int(stat.st_mtime_ns), int(stat.st_size))
    with _INDEX_CACHE_LOCK:
        cached = _INDEX_CACHE.get(key)
        if cached is not None:
            _INDEX_CACHE.move_to_end(key)
            return cached
    parsed = json.loads(path.read_text(encoding="utf-8"))
    with _INDEX_CACHE_LOCK:
        _INDEX_CACHE[key] = parsed
        _INDEX_CACHE.move_to_end(key)
        while len(_INDEX_CACHE) > _INDEX_CACHE_MAX_ITEMS:
            _INDEX_CACHE.popitem(last=False)
    return parsed


def tokenize(text: str) -> Counter[str]:
    """把文本切成稀疏词频：中文单字+相邻双字，英文/数字整词。"""
    text = text.lower()
    terms: list[str] = []
    # 英文/数字整词（化学式如 LiCoO2、MAPbI3）
    terms.extend(_WORD.findall(text))
    # 中文：单字 + bigram
    cjk_seqs = re.findall(r"[\u4e00-\u9fff]+", text)
    for seq in cjk_seqs:
        terms.extend(seq)  # 单字
        terms.extend(seq[i : i + 2] for i in range(len(seq) - 1))  # 双字
    return Counter(terms)


def build_index(chunks: list[dict[str, Any]], **_: Any) -> dict[str, Any]:
    """为 chunks 建立 TF-IDF/BM25 索引。"""
    doc_tokens = [tokenize(c["text"]) for c in chunks]
    df: Counter[str] = Counter()
    for toks in doc_tokens:
        df.update(toks.keys())  # 每篇文档里出现过的 term 记一次
    total_len = sum(sum(t.values()) for t in doc_tokens)
    for c, toks in zip(chunks, doc_tokens):
        c["tokens"] = dict(toks)
    return {
        "algorithm": "tfidf-bm25-v1",
        "chunks": chunks,
        "df": dict(df),
        "avgdl": total_len / max(len(chunks), 1),
    }


def _idf(term: str, df: dict[str, int], n: int) -> float:
    """平滑 IDF，避免新词除零。"""
    return math.log(1 + (n - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))


def score(query: str, chunk: dict[str, Any], df: dict[str, int], n: int,
          avgdl: float, k1: float = 1.5, b: float = 0.75) -> float:
    """BM25 打分。query 与 chunk 用同一套 tokenize 保证对齐。"""
    q_terms = tokenize(query)
    doc_tf = chunk.get("tokens") or tokenize(chunk["text"])
    dl = sum(doc_tf.values())
    total = 0.0
    for term, qtf in q_terms.items():
        if term not in doc_tf:
            continue
        tf = doc_tf[term]
        norm = tf + k1 * (1 - b + b * dl / max(avgdl, 1))
        # 查询词频用对数压平，避免长查询里重复词主导
        total += _idf(term, df, n) * (tf * (k1 + 1) / norm) * (1 + math.log(qtf))
    return total


def search(query: str, index: dict[str, Any], top_k: int = 5) -> list[dict[str, Any]]:
    """返回按 BM25 分数降序排列的命中片段。"""
    chunks = index.get("chunks", [])
    df = index.get("df", {})
    n = len(chunks)
    if not n:
        return []
    avgdl = index.get("avgdl") or 1.0
    scored = [
        (score(query, c, df, n, avgdl), c) for c in chunks
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "text": c["text"],
            "source": c.get("source", "unknown"),
            "score": round(s, 4),
            "chunk_id": c.get("chunk_id", i),
            **{
                key: c[key]
                for key in _RESULT_METADATA_KEYS
                if key in c and c[key] not in (None, "", [])
            },
        }
        for i, (s, c) in enumerate(scored[: min(top_k, n)])
        if s > 0
    ]
