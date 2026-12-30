# WP10.7.4 Evidence Sufficiency 规范

- 复用 `agent.quality_contract.AgentQualityAssessment`，不新建并行质量状态体系。
- 状态：`sufficient / partial / insufficient / conflicting / out_of_corpus / metadata_mismatch / low_confidence`。
- 缺失元数据记为 `unknown`；只有显式矛盾的值才记为 `mismatch`。
- 没有人工标签前，阈值只作为规则原型，`calibration_status=pending_human_labels`。
- 无证据不允许确定性材料结论；部分证据只允许部分回答；冲突进入复核。
- 单位冲突不能直接比较；计算和实验来源分开；每个 Claim 必须映射到真实 Chunk。
