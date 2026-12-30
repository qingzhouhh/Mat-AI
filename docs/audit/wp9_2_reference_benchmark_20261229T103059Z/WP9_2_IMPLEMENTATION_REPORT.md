# WP9.2 Independent Reference Benchmark 实施报告

## 结论

WP9.2 已在本地完成基准建设和连接层只读/受控验证，**没有宣布 G7 或科学验证通过**。

- Synthetic Ground Truth 已物化：45 个样本，154 条曲线，覆盖 15 个场景。
- External Reference 仅纳入许可已确认的数值记录：Starrydata2 24 条曲线、JARVIS 24 条属性记录；Materials Project 保持 `blocked_license`。
- Real-world Consistency 没有逐图授权证据，保持 `blocked_not_materialized`，未物化任何论文图片。
- Human Gold 规范和历史 WP9.0 审计保留，没有被覆盖或替代。
- 历史 Round 2 Holdout 未复用，未用于调参或晋级。

## 三层 Benchmark 边界

### 1. Synthetic Ground Truth

真值全部来自确定性生成过程，不使用模型预测或伪标签。场景族与参数族按 split 隔离：

| split | samples |
| --- | --- |
| test | 6 |
| train | 27 |
| validation | 12 |

允许主张：`synthetic_reference_accuracy`、冻结生成器上的相对回归测量。禁止映射为 `human_gold_accuracy`、真实论文泛化或生产可用准确率。

### 2. External Reference

| 来源 | 准入状态 | 记录数 | 允许主张 |
| --- | --- | --- | --- |
| jarvis | admitted_numeric_reference | 24 | ['numeric_property_agreement'] |
| materials_project | blocked_license | 0 | [] |
| starrydata2 | admitted_numeric_reference | 24 | ['numeric_point_agreement', 'unit_metadata_consistency'] |

外部数值只支持 Agreement。Starrydata2 CSV 不等于图像掩码、像素轨迹、Legend 绑定或人工 Gold 真值。JARVIS 的 `ehull` 因单位仍待确认而未纳入。

### 3. Real-world Consistency

当前状态为 `blocked_not_materialized`。没有逐图明确使用权时，不把论文图像放入正式 Benchmark；获得授权后也只能先做稳定性、连续性、单调性、单位和引用完整性检查。没有独立数值参考时不能报告 Accuracy，只能报告 Consistency 或 Heuristic。

## 冻结与可复现性

- Benchmark 根目录：`/root/autodl-tmp/mat-ai/projects/material-agent/data/benchmarks/wp9-independent-reference-v1`
- 冻结校验：`ok=True`，检查文件 500 个，外部绑定 13 个。
- `freeze.json` SHA-256：`5fc3298f35faa46aaa2c5bbd8b645e2e8ce3be2187fb8243a14b8dfd2a8b06e2`
- 根摘要：`4751e1505ce28be1c8742e32079b7df449706ba08e4f366d3302f318bf490280`

## 连接层与 G8.0

STDIO 隔离验证结果见 `STDIO_CONNECTION_AUDIT.md`；Tunnel 配置为 `contract_verified`，实时状态为 `requires_live_service`；MCP 注册基线为 7 Servers / 44 Tools。G8.0 只读 Git 审计已完成，未执行任何 Git 写操作。

## 不成立的结论

- `wp9_complete` 仍为 `false`。
- `g7_ready` 仍为 `false`。
- `scientifically_verified` 仍为 `false`。
- `release_ready` 仍为 `false`。
- 本阶段完成的是基准建设与受控验证，不是正式模型晋级。
