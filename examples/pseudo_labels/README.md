# 伪标签流程样例

这里的文件用于检查完整流程是否能运行，不包含真实图表或生产标注。共 10 个 Validation 样本任务组、6 个 Train 样本任务组（分别是 20 条和 11 条候选），以及 3 条示例审核事件。

| 文件 | 作用 |
| --- | --- |
| `validation_candidates.jsonl` | 两个示例模型对 10 个验证样本产生的候选 |
| `validation_truth.jsonl` | Validation 真值；其中 1 组所有候选均错误，用于检查精确率阈值 |
| `train_candidates.jsonl` | 覆盖自动接收、来源不足、模型分歧、必需证据缺失、硬失败和 Holdout 保护 |
| `holdout_lock.json` | 锁定 1 个 Holdout 样本和 1 个分组 |
| `review_events.json` | 接受、拒绝和退回修改示例 |

在仓库根目录运行：

```bash
PY="${MATERIAL_AGENT_PYTHON:-python}"
PILOT=data/pseudo_labels_pilot

"$PY" scripts/calibrate_pseudo_label_policy.py \
  --candidates examples/pseudo_labels/validation_candidates.jsonl \
  --truth examples/pseudo_labels/validation_truth.jsonl \
  --base-policy configs/pseudolabels/pilot_policy.json \
  --holdout examples/pseudo_labels/holdout_lock.json \
  --output-policy "$PILOT/calibrated_policy.json" \
  --report "$PILOT/calibration_report.json" \
  --target-precision 0.95 --min-validation-groups 10 --json

"$PY" scripts/build_pseudo_label_version.py \
  --root "$PILOT/registry" \
  --candidates examples/pseudo_labels/train_candidates.jsonl \
  --policy "$PILOT/calibrated_policy.json" \
  --holdout examples/pseudo_labels/holdout_lock.json \
  --version-id pseudo_pilot_v1 --json

"$PY" scripts/review_pseudo_labels.py \
  --root "$PILOT/registry" --version pseudo_pilot_v1 \
  --review examples/pseudo_labels/review_events.json --json

"$PY" scripts/validate_pseudo_label_version.py \
  --root "$PILOT/registry" --version pseudo_pilot_v1 --json
```

预期结果：

- 校准选择 `accept_threshold=0.95`，Validation 精确率 1.0、覆盖率 0.90。
- 初次构建得到 A=1、B=3、C=2；A 级样本自动进入训练导出。
- 人工接受 1 条 B 级、拒绝 1 条 A 级、退回 1 条 B 级后，训练导出仍为 1 条，且来源变为人工审核。
- Holdout 样本被拒绝，所有 Validation 样本都不进入训练导出。

完整规则和版本目录见 [伪标签、仲裁与人工审核流程](../../docs/PSEUDO_LABEL_WORKFLOW_CN.md)。
