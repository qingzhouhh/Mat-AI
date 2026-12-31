# Dense 索引恢复与切换记录

记录时间：2026-12-31T02:24:10Z

## 结论

WP10.7 隔离审计阶段生成的健康 Dense 索引已通过治理级完整性复核，并以原子目录替换方式切换到本地默认路径。切换前的损坏索引完整保留在备份目录，不覆盖任何历史 WP10.7 审计文件。

## 索引验证

- 样本数：14,877；维度：1,024。
- 非有限向量：0；零向量：0。
- 与当前 BM25 的 14,877 个 Chunk ID 完全对应。
- 缺失 Chunk ID、额外 Chunk ID、重复 Chunk ID 和重复稳定 Chunk ID 均为 0。
- Corpus Version：`2f24118a3f9425126e0ae5da72726d204c12c52d05486d274fef73e31c6824a6`。
- Index Version：`12e22ebe6257d2ba8561d69142f1f5b639d7e312ff9043a483483a976e599862`。
- Embedding 模型权重 SHA-256：`0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd`。
- 输入 BM25 索引 SHA-256：`e37c14e78b2b9ac334ba04a239db8261128136d5be561ed5d8240b7cf3aaacca`。

## 路径与回退

- 健康候选来源：`docs/audit/wp10_7_1_5_rag_20261229T183643Z/isolated_dense_index`。
- 当前默认索引：`data/semantic_index_qwen3_0.6b`。
- 原损坏索引备份：`data/backups/semantic_index_qwen3_0.6b_corrupt_20261231T022410Z`。
- 回退时恢复备份即可；但该备份会被当前完整性门禁拒绝并降级到 BM25，不能作为正常检索索引使用。

## 在线复验

服务重启并保持 `dual` 模式入口对齐后，通过 `/v1/tools/run` 调用 `search_literature`：

- Job：`job_490e4236d6de42dfa15d`
- Job 状态：`succeeded`
- 结果状态：`ok`
- `retrieval_mode=hybrid_full`
- `dense_loaded=true`
- `dense_executed=true`
- Dense 候选：30；融合候选：20；Reranker 已执行
- `degradation_reasons=[]`

该记录只说明本地索引恢复和运行链路生效，不代表人工 Relevance Gold、科学准确性验收或正式发布通过。
