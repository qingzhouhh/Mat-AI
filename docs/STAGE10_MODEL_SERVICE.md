# Stage 10 材料模型能力服务

本文说明 Stage 10 当前已经验证的材料模型能力、仍未关闭的 MatCurvs 任务，以及如何复现本机验收。Stage 10 没有完成全部任务，当前发布状态保持 `release_ready=false`。

## 当前结论

Stage 10 包含两类工作：

| 范围 | 当前状态 | 依据 |
| --- | --- | --- |
| MatCurvs 项目模型任务 | `requires_live_dataset` | 8 个任务中 4 个完成锁定 Holdout 覆盖，1 个需要复核，3 个缺少真实标注或治理数据 |
| 材料模型能力服务 | `verified_with_access_boundary` | BandGap 模型完成现有测试集复评、版本绑定、服务调用和隔离复训 |

材料模型能力通过验收不代表 Stage 10 整体完成。`stage10_fully_complete=false`、`production_model_promoted=false`、`release_ready=false` 保持不变。

## BandGap 服务

服务入口是 `model_services.BandGapService.predict(formula)`。它读取本地 `models/band_gap_rf.pkl` 和 `models/band_gap_meta.json`，输入化学式，输出带单位、模型哈希、输入哈希和限制说明的预测结果。

模型信息：

| 项目 | 内容 |
| --- | --- |
| 任务 | 根据化学式预测带隙 |
| 模型 | `RandomForestRegressor` |
| 配置 | 200 棵树，最大深度 12，最小叶节点样本 2，`random_state=42` |
| 特征 | 元素数量、原子序数、电负性、原子量的统计特征，共 11 维 |
| 输出 | 带隙，单位 eV |
| 不确定性 | 未提供校准置信区间，返回 `uncertainty_status=unavailable` |
| 数据许可 | `review_required`；上游记录为 Materials Project via HF-Mirror，再分发和正式训练许可尚未确认 |

本地现有模型的复评结果如下。评估文件是已有独立测试切分，不是本轮新建的 Holdout：

| 指标 | 数值 |
| --- | ---: |
| 测试样本 | 3,415 |
| R² | 0.6151 |
| MAE | 0.7307 eV |
| RMSE | 1.0080 eV |
| 中位绝对误差 | 0.5352 eV |
| P90 绝对误差 | 1.6234 eV |

预测只使用化学式，不包含晶体结构、缺陷、温度和实验条件。它适合作为组成级别的近似能力，不能替代 Materials Project 查询、文献证据或实验测量，也不能把测试集 R² 当成单个样本的置信度。

服务结果保留以下边界：

- `status=verified` 表示模型文件和元数据可用，推理结果可复现；
- `status=requires_live_model` 表示模型或元数据缺失；
- `status=needs_review` 表示元数据、模型文件或推理过程异常；
- 模型版本使用权重的 SHA-256，接口同时返回 `model_version` 和 `model_sha256`；
- 输入摘要、模型哈希和评估结果便于复核，但不会输出本机绝对路径。

## MatCurvs 任务缺口

现有 Stage 10 汇总报告位于 `data/reports/stage10/stage10_acceptance.json` 和 `data/reports/stage10/task_coverage.json`。8 个任务的当前覆盖情况是：

| 状态 | 任务 |
| --- | --- |
| `verified` | `axis_calibration`、`curve_count`、`curve_tracking`、`foreground` |
| `needs_review` | `embedding_centerline` |
| `requires_live_dataset` | `evidence_fusion`、`legend_binding`、`ocr` |

关闭剩余任务需要补真实标注和治理下的划分。现有 Locked L1 标注中 `legend` 标签为 0，`ocr` 没有进入任务标签；Evidence Fusion 候选文件也没有绑定当前治理划分。材料模型验收不会改写这些状态。

本阶段没有修改 MatCurvs 的 Train、Validation、Locked Holdout，没有重新训练生产权重，也没有创建正式 Release Manifest。

## 复现验收

运行完整验收，包括现有测试集复评、服务调用和临时目录隔离复训：

```bash
"$PY" scripts/run_stage10_material_acceptance.py --json
```

只检查冻结模型，不执行隔离复训：

```bash
"$PY" scripts/run_stage10_material_acceptance.py \
  --skip-reproducible-training --json
```

将候选模型写到独立目录，不覆盖 `models/`：

```bash
"$PY" scripts/train_bandgap.py \
  --output-dir data/external/derived/bandgap_candidate_v1 --json
```

默认调用 `scripts/train_bandgap.py` 且不传 `--output-dir` 时，脚本会写入 `models/`，报告中会标记 `production_weights_modified=true`。验证候选时应始终指定独立目录。

验收脚本写出两个补充报告，不覆盖已有 Stage 10 基线报告：

- `data/reports/stage10/stage10_material_model_acceptance.json`
- `data/reports/stage10/stage10_material_model_acceptance.md`

状态含义：

| 状态 | 含义 |
| --- | --- |
| `verified_with_access_boundary` | 本地材料模型能力通过，数据许可仍待复核 |
| `needs_review` | 复评、复训或服务结果需要人工核查 |
| `requires_live_model` / `requires_live_dataset` | 缺少模型或数据，不能继续给出确定结论 |
| `failed` | 验收过程本身失败 |

## 后续工作

1. 为 `legend_binding`、`ocr` 和 `evidence_fusion` 补齐真实标注，并纳入统一治理划分后再评估。
2. 复核 `embedding_centerline` 的候选审核记录，关闭 `needs_review`。
3. 在数据许可确认前，不把 BandGap 测试集指标用于正式发布声明。
4. MLIP 仍需真实权重后才能执行能量和力预测；当前没有用占位模型替代。

