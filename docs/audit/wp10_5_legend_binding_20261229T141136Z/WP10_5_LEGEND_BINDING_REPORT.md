# WP10.5 Legend Binding 阶段报告

生成时间：`2026-12-29T14:11:37+00:00`。本阶段只做数据治理准备和冻结合成域验证，不训练模型、不修改权重、不启动服务、不执行 Git 写操作。

## 结论

- 当前保留候选：`guarded_multi_evidence_v1`，状态为 `synthetic_domain_candidate_pending_human_review`。
- 候选只输出曲线与图例的待复核关联，不输出材料相、元素或样品身份。
- 真实论文的 legend 标签仍为 0，因此不能报告真实论文准确率或 Human Gold Accuracy。
- 图例定位、图例文字 OCR、标记符识别和曲线实例检测均未在本轮评测；本轮输入框和曲线实例来自冻结生成器。

## 治理数据现状

- stage4-v1：204 个样本、455 条曲线，Holdout 已锁定且未评估。
- legend task labels：0；真实论文 legend 关联不可评估。
- 当前 readiness：`requires_supervised_legend_truth`。

## 方法

1. 在给定 swatch 框内估计背景与墨迹颜色，并按水平占用段区分 solid、dashed、dotted 和 interrupted。
2. 在给定曲线 mask 内估计曲线颜色，在 centerline 上估计线型。
3. 受控候选强制要求同一 panel；颜色距离超限、线型冲突、候选过近或证据分数不足时直接 abstain。
4. 即使存在唯一高分候选，本阶段也只给出 `needs_review`，因为真实图例文字和人工确认尚未接入。

## 冻结合成 Validation

| 方法 | 条目 | 候选覆盖 | 候选一致性 | 未支持的上报绑定率 | Abstain | 人工复核 | Panel 泄漏 |
|---|---:|---:|---:|---:|---:|---:|---:|
| legacy_color_only_global | 62 | 1.0000 | 0.9194 | 1.0000 | 0.0000 | 0.0000 | 0 |
| guarded_multi_evidence_v1 | 62 | 0.8226 | 1.0000 | null | 0.1774 | 0.8226 | 0 |

Validation gate：`passed=True`；失败项：`无`。

## 冻结合成 Test 方向复核

| 方法 | 条目 | 候选覆盖 | 候选一致性 | 未支持的上报绑定率 | Abstain | 人工复核 | Panel 泄漏 |
|---|---:|---:|---:|---:|---:|---:|---:|
| legacy_color_only_global | 18 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| guarded_multi_evidence_v1 | 18 | 0.6667 | 1.0000 | null | 0.3333 | 0.6667 | 0 |

Test 仅用于方向复核，不参与选择；复核 `passed=True`。其中 `anomalous_chart` 被图型保护直接弃权，`multi_panel` 只允许同 panel 关联。

## 风险控制回归

受控失败样例 6/6 通过；覆盖跨 panel 同色、同 panel 同色歧义、线型冲突、线型匹配、唯一颜色候选和不可读 swatch。

## 证据边界

- 这里的 `candidate_proposal_agreement` 只是 `deterministic_generator_domain_candidate_agreement_not_human_gold`，不是 Human Gold Accuracy。
- `binding_accuracy` 保持 `null`：本阶段没有发出人工确认绑定；把待复核候选冒充确认结果会越过科学边界。
- 标记符识别只在契约中预留字段；冻结生成器不含 marker，因此未声称 marker 已通过评测。
- 当前未修改 WP10.1–WP10.4、Stage 4 Holdout、Round 2 Holdout、生产配置或模型权重。

## 下一步

先按 `LEGEND_BINDING_ANNOTATION_PLAN.md` 补真实论文人工图例标注与图片权利记录，再接入真实 OCR/标记符证据。WP10.6 尚未启动。

状态保持：`model_promotion_allowed=false`、`release_ready=false`、`wp10_6_started=false`。
