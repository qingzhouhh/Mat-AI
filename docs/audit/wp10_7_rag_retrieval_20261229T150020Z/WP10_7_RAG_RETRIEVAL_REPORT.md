# WP10.7 RAG Retrieval 阶段报告

生成时间：`2026-12-29T15:01:04+00:00`。本阶段只在本地做只读索引审计、隔离模型推理、受控对照实验和测试；不启动或停止服务、不修改生产检索路径、不训练模型、不下载依赖或权重、不触碰 MatCurvs Holdout，也不执行 Git 写操作。

## 结论

- 对比实验 arm 数：`14`；受控查询数：`12`。
- BM25 索引：`14877` 条；Dense 索引：`14872` 条；差 `5` 条，`index_consistency_verified=false`。
- Dense 索引与当前 Embedding 模型的抽样自洽检查：`dense_alignment_verified=false`，最小 cosine=`null`。
- 评分参考是 `controlled_corpus_derived_title_reference_not_human_gold`，不是独立人工 Gold；不能据此报告科学准确率。
- 待人工复核候选：`none`；状态：`degraded_run_no_candidate_selected`。
- 本阶段不晋级生产模型或检索配置；`model_promotion_allowed=false`、`scientific_validation_complete=false`、`release_ready=false`。

## 模型资产绑定

| 资产 | Binding | Revision | License | 权重 SHA-256 | 状态 |
|---|---|---|---|---|---|
| `rag-qwen3-embedding-0-6b` | True | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | `Apache-2.0` | `0437e45c94563b09...` | `ready` |
| `rag-bge-reranker-v2-m3` | True | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` | `Apache-2.0` | `d9e3e081faff1eef...` | `ready` |

两模型均只从 Manifest 绑定的已有本地目录加载，没有重新下载或修改权重。权重完整性和推理加载成功只说明运行资产可用，不等同于检索科学有效。

## 索引与切块审计

- BM25：`14877` chunks，`259` 个来源，`14760` 个规范化证据组。
- 规范化重复文本：`117` 组，涉及 `234` 行；其中同源重复 `20` 组、跨源重复 `97` 组。
- Dense 缺失 chunk_id：`[14872, 14873, 14874, 14875, 14876]`；`index_consistency_verified=false` 时必须先重建并审计 Dense 索引，不能把完整索引作为既成事实。
- chunk 长度：min=`22`，median=`1200.0`，P95=`1200.0`，max=`2398`。本阶段没有重建切块索引，切块建议仅作为后续工作。
- 元数据覆盖率：year `7760`、doi `7523`、journal `663`、authors `278`；缺失字段在过滤时按 fail-closed 处理。

## 受控检索对照

查询来自语料文档标题的受控改写，相关性按 `target_title` 规则绑定为该文档的全部 chunk，并把规范化相同的文本视为同一证据组。这个基准用于检查检索管线、排序、去重、引用和降级行为，不构成独立 Relevance Gold。

| Arm | 模式 | Rerank MaxLen/N | Dedup | Recall@5 | MRR@5 | NDCG@5 | Hit@5 | Citation | P95 ms |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `bm25_only_coarse30` | `bm25` | `-`/`0` | `none` | 0.5601 | 0.8333 | 0.7373 | 0.8333 | 1.0000 | 0.2 |
| `dense_only_coarse30` | `dense` | `-`/`0` | `none` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0 |
| `hybrid_equal_coarse10` | `hybrid` | `-`/`0` | `none` | 0.5601 | 0.8333 | 0.7373 | 0.8333 | 1.0000 | 0.3 |
| `hybrid_equal_coarse30` | `hybrid` | `-`/`0` | `none` | 0.5601 | 0.8333 | 0.7373 | 0.8333 | 1.0000 | 0.2 |
| `hybrid_bm25_heavy_coarse30` | `hybrid` | `-`/`0` | `none` | 0.5601 | 0.8333 | 0.7373 | 0.8333 | 1.0000 | 0.2 |
| `hybrid_dense_heavy_coarse30` | `hybrid` | `-`/`0` | `none` | 0.5601 | 0.8333 | 0.7373 | 0.8333 | 1.0000 | 0.2 |
| `hybrid_equal_rerank512_n20` | `hybrid` | `512`/`20` | `none` | 0.5837 | 0.7917 | 0.7525 | 0.8333 | 1.0000 | 0.3 |
| `hybrid_dense_heavy_rerank512_n20` | `hybrid` | `512`/`20` | `none` | 0.5837 | 0.7917 | 0.7525 | 0.8333 | 1.0000 | 0.4 |
| `hybrid_equal_rerank512_n20_dedup` | `hybrid` | `512`/`20` | `exact_text` | 0.5956 | 0.7917 | 0.7646 | 0.8333 | 1.0000 | 0.3 |
| `hybrid_dense_heavy_rerank512_n20_dedup` | `hybrid` | `512`/`20` | `exact_text` | 0.5956 | 0.7917 | 0.7646 | 0.8333 | 1.0000 | 0.4 |
| `hybrid_dense_heavy_rerank256_n20_dedup` | `hybrid` | `256`/`20` | `exact_text` | 0.5904 | 0.7917 | 0.7557 | 0.8333 | 1.0000 | 0.3 |
| `hybrid_dense_heavy_rerank768_n20_dedup` | `hybrid` | `768`/`20` | `exact_text` | 0.5956 | 0.7917 | 0.7678 | 0.8333 | 1.0000 | 0.4 |
| `hybrid_dense_heavy_rerank512_n10_dedup` | `hybrid` | `512`/`10` | `exact_text` | 0.5915 | 0.7917 | 0.7537 | 0.8333 | 1.0000 | 0.3 |
| `hybrid_dense_heavy_rerank512_n30_dedup` | `hybrid` | `512`/`30` | `exact_text` | 0.6095 | 0.8333 | 0.7825 | 0.9167 | 1.0000 | 0.4 |

## 候选门禁与控制检查

- 基线 arm：`hybrid_equal_rerank512_n20`；候选 arm：`hybrid_dense_heavy_rerank512_n20_dedup`。
- 候选门禁：`passed=false`；详情见 JSON。
- 元数据过滤控制：`5/5`；缺字段过滤按失败处理。
- 模型缺失降级控制：`passed=true`；不会伪装成 hybrid。
- 引用篡改检测：`passed=true`；引用绑定只证明 chunk 和文件内文本一致，不证明主张成立。
- 语料外负向查询返回结果数（基线/候选）：`10` / `10`。当前未校准拒答阈值，不能把返回结果视为已支持的科学主张。

## 指标边界

- 已测量：受控参考上的 Recall@K、MRR、NDCG、Evidence Hit Rate、引用绑定一致率和本地隔离推理 P95。
- 未测量：独立人工 Relevance Gold、Unsupported Claim Rate、答案级事实正确率、生产 MCP/HTTP/Tunnel 延迟和生产缓存行为。
- Unsupported Claim Rate 需要真实生成 claim 与独立 claim-level 支持判断；本阶段只返回证据，未生成答案，因此保留为 `not_evaluable_retrieval_only`，不伪造数值。
- 索引存在 `5` 条 Dense 缺失、`117` 组重复文本和元数据覆盖缺口；在重建索引、补充独立真值和完成服务级回归前不能晋级。
