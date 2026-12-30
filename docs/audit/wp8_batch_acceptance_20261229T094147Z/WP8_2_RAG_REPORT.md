# WP8.2 RAG 模型绑定与真实检索

- Qwen3-Embedding-0.6B 与 BGE Reranker v2-m3 均通过 Manifest 资产 ID 与 config 绝对存储根统一绑定：True。
- 真实混合检索返回 `hybrid_full`，执行链为 `bm25+dense-rrf+bge-rerank`，结果数 2，耗时 3.881 秒。
- Embedding 与 Reranker 实际加载：True / True；本次请求无降级：True。
- 缺失模型路径会返回 `embedding_model_missing` 并明确降级到 BM25，不伪装 hybrid 成功。
- 索引数量仍不一致：BM25 14877，Dense 14872，差值 5；`index_consistency_verified=false`。

## 边界

真实推理已验证运行可用；由于索引差 5 条且没有独立科学真值，当前不宣称索引完全一致或科学准确性通过。
