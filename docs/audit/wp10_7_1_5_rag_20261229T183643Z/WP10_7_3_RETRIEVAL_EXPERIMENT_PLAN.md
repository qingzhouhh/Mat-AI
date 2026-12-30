# WP10.7.3 检索实验计划

- 固定基线：`hybrid_rrf_equal_c30_rerank512_n20_dedup_after`。
- 预注册候选：`hybrid_rrf_equal_c50_rerank512_n20_dedup_after`。
- 评估参考：历史 12 条标题派生 Controlled Reference，不是人工 Gold。
- 消融 arm 数：`18`；不做全排列穷举。
- 变量覆盖：BM25/Dense/Hybrid、RRF/Weighted、权重 0.3/0.7 到 0.7/0.3、候选 Top-K 20/50/100、Reranker 输入 20/50、去重 Fusion 前/后、元数据过滤 Retrieval 前/后。
- 门禁：Recall@5/10、MRR@5、NDCG@5、查询类别、条件匹配、引用有效性、P95 延迟；门槛在配置中预注册。
