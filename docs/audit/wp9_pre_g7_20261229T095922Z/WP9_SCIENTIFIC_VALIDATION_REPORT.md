# WP9 科学质量验证阶段报告（G7 前）

- 生成时间：`2026-12-29T09:59:22+00:00`
- 状态：`pre_g7_ready_blocked_by_independent_gold`
- `scientifically_verified = false`
- `release_ready = false`

## 阶段完成度

| 工作包 | 当前状态 | 说明 |
| --- | --- | --- |
| WP9.0 | `verified_historical_audit` | 完成 Stage 4–10 历史训练、数据、权重、指标和 Serving 路径只读审计 |
| WP9.1 | `protocol_defined` | 已定义标注状态、双人标注、仲裁和 abstain 规则 |
| WP9.2 | `blocked_not_materialized` | 规范已定义，未创建任何未经授权的样本或标签 |
| WP9.3 | `metric_contract_defined_not_executed` | MatCurvs 指标契约已定义，分数保持 null |
| WP9.4 | `metric_contract_defined_not_executed` | 其他材料工具评测维度已定义，未执行 |
| WP9.5 | `historical_analysis_complete_no_new_eval` | 仅复用历史已消耗 Holdout 的错误分析 |
| WP9.6 | `specification_ready_not_rewired` | 已交付质量契约文档和 JSON Schema |
| WP9.7 | `definition_ready_not_executed` | E2E 科学有效率已定义，缺少独立 Gold |

## 最终停止状态

- `wp9_complete=false`
- `g7_ready=false`
- `gold_dataset_materialized=false`
- `formal_evaluation_executed=false`
- `scientifically_verified=false`
- `release_ready=false`

## G7 前必须补齐

- `authorized_source_registry`：需要逐图记录来源与图片使用权的获批 Source Registry。
- `independent_paper_groups`：新数据集必须与既有 MatCurvs Train/Validation/Holdout 及 Round 2 论文组隔离。
- `double_human_annotation`：需要两名独立人工标注者、争议仲裁和不可变修订记录。
- `annotation_protocol_approved`：人工确认 WP9.1 标注状态、字段、仲裁和 abstain 规则。
- `metrics_and_thresholds_approved`：人工确认 WP9.3-9.5 指标、容差、分母和停止条件。
- `sealed_holdout_and_execution_authorization`：Holdout 封存、保管人批准和正式评测执行授权。

完成上述条件并经人工确认后方可进入正式 WP9 评测；本轮在这里暂停。
