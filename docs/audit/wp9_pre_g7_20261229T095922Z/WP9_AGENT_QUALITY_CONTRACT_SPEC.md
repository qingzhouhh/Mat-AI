# WP9.6 Agent Quality Contract Specification

这份规范把 WP8 已实现的质量状态与 WP9 科学验证边界对齐；本阶段只定义规范，不重写 Agent。

## 状态与动作

| 状态 | 是否能给结论 | 呈现方式 | 默认动作 |
| --- | --- | --- | --- |
| `verified` | 是，仅限当前工具范围 | `conclusive` | `continue` |
| `degraded` | 是，但必须保留限制 | `caveated` | `degrade` |
| `needs_review` | 否 | `review_only` | `needs_review` |
| `failed` | 否 | `error_only` | `retry` 或 `fail` |

## 判定边界

- 模型加载成功、进程返回数值或文件存在，都不能单独判为科学 `verified`。
- 像素坐标、未标定 y 轴、未确认 Legend、未完成人工审核时，不得输出定量或确定性科学结论。
- 多工具合并按 `failed > needs_review > degraded > verified` 传播，后续成功不能洗掉前序问题。
- `confidence` 是规则或模型自检分，不是统计准确率。
- 缺少独立 Gold Dataset 时，Agent 最多标注“实现/契约已验证”，不得声称“科学准确率已验证”。

## Trace 必备字段

`schema_version`, `status`, `answer_allowed`, `presentation_mode`, `confidence`, `warnings`, `evidence_refs`, `model_id`, `model_version`, `data_version`, `trace_id`, `review_required`, `evidence_sufficiency`, `next_action`, `retryable`, `boundary`。
