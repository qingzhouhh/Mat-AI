# WP10.7.3 优化决策

- 基线：`hybrid_rrf_equal_c30_rerank512_n20_dedup_after`；预注册候选：`hybrid_rrf_equal_c50_rerank512_n20_dedup_after`。
- 候选门禁：`failed`。
- Recall@5 比值：`0.97406`；Recall@10 比值：`0.97444`。
- MRR@5 比值：`1.0`；NDCG@5 比值：`0.988349`。
- P95 延迟比值：`0.985934`。
- 元数据控制通过：`True`。
- 结论：`retain_baseline_no_candidate_selected`。
- 没有独立人工 Relevance Gold，不能做生产晋级。
