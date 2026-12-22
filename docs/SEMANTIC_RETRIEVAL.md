# Semantic Retrieval Upgrade

## Models

Installed under the local model disk:

```text
/root/autodl-tmp/local-llama/models/Qwen3-Embedding-0.6B
/root/autodl-tmp/local-llama/models/BAAI-bge-reranker-v2-m3
```

The source archive is `/root/WSDownload.zip`; both extracted model directories
are retained without external API calls.

## Pipeline

```text
query
-> BM25 top 30
-> Qwen3-Embedding dense top 30
-> reciprocal-rank fusion
-> BGE reranker on top 20
-> document metadata enrichment (title/authors/year/journal/page/section)
-> query-entity grounding
-> final evidence chunks
```

Configured fallback:

```text
insufficient CUDA memory / CUDA unavailable
-> BM25 only with an explicit degradation reason

missing dense index or embedding model
-> BM25, or BM25 + reranker if only dense is unavailable

missing reranker
-> BM25 + dense + RRF, without reranking
```

`##20261215 qing.zhou [PROJECT-ONLY]` 检索后的实体校验不再只检查人名/团队。
当前覆盖：

- 人名、课题组/团队；
- 大学、学院、研究所、实验室、公司等机构；
- 化学式与常见中文材料名；
- 引号中的完整实体，例如 `"Co/Ni/Cu-BHT"`；
- 谱图轨道标签，例如 `XPS Si 2p`（同时匹配 `Si2p`）。

常见化学式拼写会做确定大小写修正（如 `NaCL -> NaCl`、`SIO2 -> SiO2`）。
对同一实体允许保守别名，例如 `LiCoO2` 同时匹配 `钴酸锂`，但不会把“仅语义相近、
并未出现该实体”的片段归因给查询对象。

检索结果的 `meta.entity_grounding` 固定报告：

```json
{
  "checked": true,
  "matched": false,
  "missing_entities": ["刘建军课题组"],
  "candidate_count": 3,
  "returned_count": 0,
  "discarded_results": 3,
  "action": "entity_not_in_local_corpus"
}
```

如果文档本身是论文型材料，系统会从本地 Markdown 的首段抽取标题、作者、年份、
期刊、页码和章节并附加到命中结果。作者/团队/机构只有在当前文档元数据或非参考
文献正文中出现时才算 grounded；参考文献列表中的同名作者不会把一篇论文错误归属
给该实体。通识手册也不会被误抽成论文作者块。

在 Agent 层，`entity_not_in_local_corpus` 或已有可用文献证据会直接结束循环并
生成答案，不再调用 14B planner 重复选同一个工具，也不会出现
`search_literature -> skip search_literature` 的历史 trace。

Tool results preserve:

- BM25 score;
- dense cosine score;
- rerank score;
- source and chunk ID.

The `meta` object reports what actually ran, not only what was configured:

```json
{
  "algorithm": "tfidf-bm25-v1",
  "retrieval_mode": "bm25_only",
  "requested_dense": true,
  "requested_reranker": true,
  "dense_loaded": false,
  "reranker_loaded": false,
  "dense_available": false,
  "reranker": false,
  "rrf": false,
  "degraded": true,
  "degradation_reasons": ["insufficient_cuda_memory"],
  "cuda_free_gib": 0.046,
  "cuda_min_free_gib": 1.5
}
```

Reason codes include:

```text
cuda_unavailable
insufficient_cuda_memory
cuda_out_of_memory
torch_cuda_probe_failed
dense_index_missing
embedding_model_missing
dense_component_load_failed
reranker_model_missing
reranker_load_failed
```

Do not describe a BM25-only fallback as full hybrid RAG. The default safety
threshold is `MATERIAL_AGENT_RETRIEVAL_CUDA_MIN_FREE_GIB=1.5`. When the shared
24 GiB GPU does not have enough free memory, retrieval deliberately reports
`bm25_only` plus the concrete reason. This is a resource decision, not a silent
algorithm switch.

Transient CUDA OOM state is cached only for a short TTL controlled by
`MATERIAL_AGENT_SEMANTIC_DEGRADE_RETRY_SECONDS` (default 30 s). It previously
stayed degraded for the lifetime of the MCP process even after GPU memory was
released. The TTL keeps failure cheap while allowing recovery without restarting
the service.

When fallback occurs, the outer `ToolResultEnvelope.status` is also `degraded`
and `fallback_reason` carries the reason code; the response is not labelled as
an ordinary success merely because BM25 returned chunks.

## Local index

Implementation:

```text
agent/semantic_retrieval.py
scripts/build_semantic_index.py
data/semantic_index_qwen3_0.6b/
```

Current index:

```text
14,872 chunks
1,024 dimensions
about 58 MiB float32
```

The accompanying `data/index.json` remains the source of chunk metadata and
BM25 scoring.

## Rebuild commands

```bash
/root/autodl-tmp/local-llama/venv/bin/python scripts/build_index.py

/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/build_semantic_index.py \
  --batch-size 24 \
  --max-length 1024 \
  --output data/semantic_index_qwen3_0.6b
```

The MCP `materials-literature` process must be restarted after the index or
retrieval code changes because it caches semantic models. It is one shared
process for all workers: Qwen3-Embedding and the BGE reranker are loaded once
instead of once per worker or per request.

`scripts/run_mcp_http.py` calls the literature server warmup before accepting
requests. The warmup loads the parsed BM25 index, Qwen3 embedding model, dense
index and BGE reranker. Set `MATERIAL_AGENT_SEMANTIC_WARMUP=false` to defer
that work when startup time matters more than first-query latency. On the
2026-12-15 local restart, warmup succeeded with `retrieval_mode=hybrid_full` and
reported `cuda_free_gib=13.938` before model loading.

The 46 MB JSON index is parsed once per process and invalidated by path, mtime
and size. Complete search results use a bounded 128-entry process LRU keyed by
query, top-k, index version and active semantic components. Cached responses
return `meta.cache_hit=true`.

## Validation

Both model inference paths passed local smoke tests:

- Qwen3 embedding produced normalized 1024-D vectors and a relevant Mn
  phosphor passage scored `0.789` against an unrelated passage at `0.438`;
- BGE reranker assigned the relevant Mn passage sigmoid score `0.0871`
  versus `0.000053` for an unrelated LiCoO2 passage.

The scores are relative ranking signals, not scientific confidence.

## Current caveat

The actual path can change with GPU pressure. Always inspect
`meta.retrieval_mode`, `meta.dense_loaded`, `meta.reranker_loaded` and
`degradation_reasons`; configuration alone is not evidence that dense/rerank
actually ran.

Live checks after the 2026-12-15 restart:

```text
刘建军课题组做什么的
-> results=0, action=entity_not_in_local_corpus,
   retrieval_mode=hybrid_full

孙炳恒是做什么材料的
-> results=2 (a488, 9132), action=grounded,
   reference-only 902 filtered, retrieval_mode=hybrid_full
```

Shared dense/reranker services remove duplicate model loading and make all
workers see the same retrieval behavior. They do not create extra GPU compute:
concurrent VLM, embedding/reranker and 14B chat inference still compete for the
same single-GPU ceiling.

Several legacy source fields still contain Windows `D:\Mat-AI` paths from the
original uploaded corpus. New Mn-paper records use resolved Linux batch paths.
A later corpus-normalization migration should rewrite source paths without
changing chunk IDs.
