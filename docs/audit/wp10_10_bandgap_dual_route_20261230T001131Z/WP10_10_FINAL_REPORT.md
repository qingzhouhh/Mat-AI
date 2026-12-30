# WP10.10 BandGap 双路线训练准备与数据准入闭环报告

生成时间：`2026-12-30T00:11:31+00:00`

## 最终状态

- 路线 A 输入 Guard：**已实现并完成本地调用验证**。
- 路线 A 历史 RF 调用准入：**已实现并完成本地调用验证**；没有训练、微调或替换 RF。
- 路线 B 结构数据准备：**证据分级和 Schema 已完成，正式候选训练数据仍被阻断**。
- verified structure pairing：`0`。
- 可进入未来结构训练的正式记录数：`0`。
- `training_authorized=false`。
- `training_readiness_state=training_blocked`。
- `structure_model_state=structure_model_blocked`。
- `release_ready=false`。

本阶段只完成训练前治理与准入准备，不构成训练授权、模型晋级、正式 Release Manifest 或发布许可。

## 路线 A：历史成分 RF 安全调用

- 输入 Guard 状态矩阵：`True`。
- Guard 对 `SiO2` 计算的 11 维向量与旧 `featurize()` 完全一致：`True`。
- `Ac/Np/Pa/Pu` 等不支持元素返回 `unsupported_input`；`He/Ne/Ar` 必需电负性缺失返回 `missing_feature`，绝不静默填 2.0。
- 模型准入、权重 SHA 校验和拒绝后零推理调用证据：`True`。
- Agent/MCP 兼容性及状态语义：`True`。
- 输出保留模型指纹、输入指纹、Trace ID 和证据引用；不伪造校准置信区间，不将执行成功改写为科学验证成功。

适用范围和拒绝策略见 `BANDGAP_RF_APPLICABILITY.md`。

## 路线 B：结构模型数据准备

- 17,073 条标签样本全部完成重新分级：`candidate=13190`、`ambiguous=3777`、`unmatched=106`、`verified=0`、`rejected=0`。
- 所有结构候选均保留；未自动选取第一候选，未将公式匹配标记为结构验证。
- 本地结构来自 `summary.jsonl` 嵌入结构记录，没有独立 CIF 文件链，因此分别记录嵌入结构摘要与坐标指纹，文件字段保持缺失。
- JARVIS 75,993 条 OptB88vdW 记录保持独立方法域，不并入现有 BandGap 标签。
- 未来 CGCNN/MEGNet Schema、去重与分组规则、结构/化学体系/来源隔离规则已建立，但当前正式候选训练集为空。

独立评测设计状态：`blocked`。内部 70/15/15 切分没有被当作独立 Holdout；当前也没有授权的独立 BandGap 来源。

## 保留与未解决项

1. 数据训练许可仍为 `review_required` / `pending_review`。
2. 19 条标签审核项仍需人工处置。
3. verified structure pairing 为 0，计算方法与结构来源链不足。
4. 没有独立 BandGap 评测集。
5. 没有训练授权。
6. MatCurvs Holdout 未触碰，也未复用。
7. GPU 完整性、生产服务和正式 Release 不在本阶段授权范围内。

因此，WP10.10 的治理与准入闭环完成，不等于模型训练就绪或发布就绪。
