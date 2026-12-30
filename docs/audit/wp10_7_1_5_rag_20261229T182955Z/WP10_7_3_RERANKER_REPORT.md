# WP10.7.3 Reranker 报告

以下均为 Controlled Reference 探索结果，不是人工 Gold 准确率。

| Arm | Recall@5 | NDCG@5 | MRR@5 | P95 ms |
|---|---:|---:|---:|---:|
| `hybrid_rrf_equal_c20_rerank512_n20_dedup_after` | 0.652927 | 0.843028 | 0.891667 | 730.9 |
| `hybrid_rrf_equal_c30_rerank512_n20_dedup_after` | 0.64251 | 0.832095 | 0.875 | 709.2 |
| `hybrid_rrf_equal_c30_rerank512_n50_dedup_after` | 0.64251 | 0.832095 | 0.875 | 1079.6 |
| `hybrid_rrf_equal_c30_rerank512_n20_dedup_before` | 0.630605 | 0.819922 | 0.875 | 571.8 |
| `hybrid_rrf_equal_c50_rerank512_n20_dedup_after` | 0.625843 | 0.8224 | 0.875 | 700.5 |
| `hybrid_rrf_0604_c30_rerank512_n20_dedup_after` | 0.609524 | 0.782466 | 0.833333 | 704.9 |
| `hybrid_rrf_0406_c30_rerank512_n20_dedup_after` | 0.605704 | 0.822521 | 0.902778 | 714.7 |
| `hybrid_rrf_equal_c100_rerank512_n20_dedup_after` | 0.592857 | 0.77669 | 0.833333 | 651.2 |
