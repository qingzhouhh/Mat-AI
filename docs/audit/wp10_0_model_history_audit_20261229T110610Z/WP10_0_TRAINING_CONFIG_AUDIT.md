# WP10.0 训练配置审计

生成时间：`2026-12-29T11:06:13+00:00`  
本报告检查配置声明与当前训练代码是否一致，不修改训练脚本、配置或权重。

## 配置清单

| 配置文件 | Schema | 数据划分语义 | 优化器/估计器 | LR 或搜索空间 | 损失/目标 |
| --- | --- | --- | --- | --- | --- |
| configs/model_optimization/curve_count_candidate_v1.json | mat-ai/curve-count-training-config/v1 | fit=train; select=val | Ridge | [0.01, 0.1, 0.5, 2.0, 10.0] | estimator objective |
| configs/model_optimization/embedding_candidate_v2.json | mat-ai/embedding-training-config/v1 | 字段声明=train,val | AdamW | 5e-06 | {'embedding_weight': 0.5, 'centerline_weight': 0.5, 'margin': 1.5, 'aux_weight': 0.1, 'precision_weight': 0.0} |
| configs/model_optimization/foreground_candidate_v1.json | mat-ai/foreground-training-config/v1 | 字段声明=train,val | AdamW | 隐含/不适用 | {'mode': 'bce_dice_iou', 'weights': {'bce': 0.5, 'dice': 0.3, 'iou': 0.2}} |
| configs/model_optimization/foreground_candidate_v2_official_iou.json | mat-ai/foreground-training-config/v1 | 字段声明=train,val | AdamW | 隐含/不适用 | {'mode': 'official_iou', 'source_weighting': {'real_weight': 4.0, 'synthetic_weight': 1.0}} |
| configs/model_optimization/foreground_candidate_v3_synth2000.json | mat-ai/foreground-training-config/v1 | 字段声明=train,val | AdamW | 隐含/不适用 | {'mode': 'official_iou', 'source_weighting': {'real_weight': 4.0, 'synthetic_weight': 1.0}} |
| configs/model_optimization/tracking_candidate_v1.json | mat-ai/tracking-training-config/v1 | fit=train; select=val | LogisticRegression | 隐含/不适用 | estimator objective |

## 当前实现摘要

| 任务 | 模型 | 优化器 | 损失/目标 | 选择依据 |
| --- | --- | --- | --- | --- |
| Foreground | Mask2FormerStyleModel (MiT-B3 encoder, 256 hidden, 12 queries, 3 decoder layers) | AdamW | {'bce_dice_iou': {'bce': 0.5, 'dice': 0.3, 'iou': 0.2}, 'official_iou': {'form': 'source-weighted soft IoU', 'real_weight_default': 3.0, 'synthetic_weight': 1.0}} | validation IoU, F1, or legacy validation LR@0.5 |
| Embedding / Centerline | EmbeddingCenterline / Independent / Precision variants | AdamW | foreground BCE/Dice/IoU union term plus weighted centerline, pull/push embedding and optional Tversky precision terms | validation embedding LR@0.5, centerline F1, or 0.7/0.3 composite |
| Curve Tracking | Linear pair scorer | lbfgs | balanced binary logistic objective | validation curve LR@0.5 plus tie-breakers |
| Curve Count | Ridge regression | closed-form Ridge | squared error + L2 | validation exact_k_rate |
| BandGap | RandomForestRegressor | tree ensemble | squared error impurity | fixed existing test file (not independent Holdout) |

### Foreground 实现

- 模型：`Mask2FormerStyleModel`，MiT-B3 encoder，hidden 256，12 queries，3 decoder layers。
- 优化：AdamW，weight decay `0.05`，脚本默认学习率 `5e-05`，warmup 默认 `2`，梯度裁剪 `1.0`。
- 损失：默认 `bce_dice_iou` 为 `0.5*BCE + 0.3*Dice + 0.2*IoU`；另一个模式为 real/synthetic 来源加权的 soft IoU。
- 增强：亮度/对比度/gamma/HSV/噪声/模糊/JPEG，水平翻转，约 ±2° 旋转和 0.94–1.06 缩放。
- 推理与后处理：query、aux 或 fused head 输出概率；治理评测使用阈值 0.5；实例拆分依赖前景门控与聚类。

### Embedding / Centerline 实现

- 优化：AdamW，weight decay `0.05`，脚本默认学习率 `2e-05`，梯度裁剪 `1.0`。
- 损失：前景 union 项 + centerline 项 + embedding pull/push 项 + 可选 Tversky precision 项；默认 embedding/centerline 权重均为 `0.5`，margin 默认 `1.5`。
- 选择：Validation 的 embedding LR@0.5、centerline F1 或二者加权 composite。
- 评测：前景门控后使用 KMeans 与 Hungarian 匹配；该步骤是评测协议的一部分，不能单独证明真实实例分离能力。

### 线性/树模型实现

- Curve Tracking：`LogisticRegression`，`class_weight=balanced`，`solver=lbfgs`，对同曲线正样本和不同曲线/非相邻负样本训练，输出阈值默认 0.5。
- Curve Count：Ridge 回归，先标准化特征再导出线性权重，按 Validation Exact-K 选择 alpha；输出取整后可选 abstention margin。
- BandGap：{'n_estimators': 200, 'max_depth': 12, 'min_samples_leaf': 2, 'random_state': 42, 'n_jobs': 2}；输入为 `agent/featurize.py` 的 11 维成分统计，不包含晶体结构、温度、缺陷或实验条件。

## 配置与可复现性发现

| 编号 | 等级 | 位置 | 发现 |
| --- | --- | --- | --- |
| split_language_ambiguity:embedding_candidate_v2 | medium | configs/model_optimization/embedding_candidate_v2.json | dataset.training_splits declares ['train', 'val'], while the current training scripts fit on train and use val only for checkpoint selection. |
| split_language_ambiguity:foreground_candidate_v1 | medium | configs/model_optimization/foreground_candidate_v1.json | dataset.training_splits declares ['train', 'val'], while the current training scripts fit on train and use val only for checkpoint selection. |
| implicit_foreground_learning_rate:foreground_candidate_v1 | medium | configs/model_optimization/foreground_candidate_v1.json | The training config does not declare learning_rate. The actual command has no --lr override, so the script default 5e-05 applies. |
| split_language_ambiguity:foreground_candidate_v2_official_iou | medium | configs/model_optimization/foreground_candidate_v2_official_iou.json | dataset.training_splits declares ['train', 'val'], while the current training scripts fit on train and use val only for checkpoint selection. |
| implicit_foreground_learning_rate:foreground_candidate_v2_official_iou | medium | configs/model_optimization/foreground_candidate_v2_official_iou.json | The training config does not declare learning_rate. The actual command has no --lr override, so the script default 5e-05 applies. |
| split_language_ambiguity:foreground_candidate_v3_synth2000 | medium | configs/model_optimization/foreground_candidate_v3_synth2000.json | dataset.training_splits declares ['train', 'val'], while the current training scripts fit on train and use val only for checkpoint selection. |
| implicit_foreground_learning_rate:foreground_candidate_v3_synth2000 | medium | configs/model_optimization/foreground_candidate_v3_synth2000.json | The training config does not declare learning_rate. The actual command has no --lr override, so the script default 5e-05 applies. |
| descriptive_config_not_bound_to_foreground_embedding_cli | high | configs/model_optimization | Foreground and embedding candidate JSON files are not accepted by or referenced in the corresponding training commands. The CLI arguments, code defaults, and training_run.json are the operative record. |
| declared_real_weight_mismatch | high | configs/model_optimization | The official_iou training JSON files declare source_weighting.real_weight=4.0, but the candidate commands do not pass --real-weight, so the current script default 3.0 applies. |
| legacy_runs_missing_config_manifest | high | training_runs | Only a minority of historical run directories contain run_manifest.json or an explicit config. |

## 判断

- Foreground 和 Embedding 的 JSON 配置文件是说明性配置，不是训练脚本实际读取的配置文件；当前生产候选命令以 CLI 参数和代码默认值为准。
- `['train', 'val']` 容易被误解为“把 Validation 用来训练”。代码实际是用 Train 拟合，Validation 只用于选择 checkpoint，但配置字段应澄清。
- Foreground 配置没有显式记录学习率，实际运行依赖脚本默认值；WP10.1 必须先冻结有效参数，不能事后补写一个看似原始的配置。
- 当前不修改这些历史文件，避免把审计动作变成对历史实验的改写。
