# MatCurvs 第 2 轮受控实验

日期：2026-12-27
状态：Train/Validation 与一次性正式 Holdout 门禁均已完成；候选未通过门禁，保留基线，规则默认关闭

本地机器可读结果：

- `data/reports/matcurvs_round2/span_filter_scoped_candidate_v1/round2_span_filter_report.json`
- `data/reports/matcurvs_round2/integrated_span_filter_train_v3/round2_train_baseline.json`
- `data/reports/matcurvs_round2/integrated_span_filter_val_v3/round2_val_baseline.json`
- `data/reports/matcurvs_round2/span_filter_scoped_candidate_v1/candidate_freeze.json`
- `data/reports/matcurvs_round2/formal_holdout_gate_v1/gate_report.json`
- `data/reports/matcurvs_round2/formal_holdout_execution_ledger/matcurvs-round2-short-span-v1.json`

早期 `span_filter_candidate_v1` 未纳入图型保护，仅保留作历史记录，不作为本轮候选依据。本节以下阈值表和候选结论均采用图型保护后的 `span_filter_scoped_candidate_v1` 以及真实链路 `v3` 报告。

## 1. 范围与约束

规则设计与阈值选择只使用治理后的 Train 和 Validation，按 `paper_id` 做 5 折分组。锁定 Holdout 不参与规则设计或阈值选择，仅在候选冻结后通过一次性正式门禁读取。实验不修改生产模型、服务或配置，不生成新的 Release Manifest。

数据口径：

| Split | 有效面板 | 曲线真值 | 论文/分组 |
| --- | ---: | ---: | ---: |
| Train | 90 | 196 | 64 |
| Validation | 22 | 51 | 19 |

每个面板使用独立空缓存和独立输出目录，真实调用生产 `extract_curves`。因此本报告衡量的是端到端自动 K 结果，不是 Oracle-K。

## 2. 当前端到端基线

| Split | Exact-K | MAE | 过计数 | 欠计数 | Panel LR@0.5 | Curve LR@0.5 | Mean IoU | 执行失败 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 0.6889 | 0.3889 | 0.2667 | 0.0444 | 0.5963 | 0.6480 | 0.5271 | 0 |
| Validation | 0.6364 | 0.4545 | 0.2273 | 0.1364 | 0.5598 | 0.5686 | 0.4949 | 0 |

Train 的 P50/P95 延迟为 `3.88s / 13.02s`，Validation 为 `3.75s / 15.65s`。所有面板均未触发工具回退。

确定性计数信号基线明显更弱：Train Exact-K 为 0.4778、MAE 为 0.9111；Validation 为 0.5000、MAE 为 0.7273。真实抽取链路因此不能再被描述成简单的信号计数。

## 3. 错误结构

Train 共有 28 个计数错误面板：

- 20 个面板的所有计数证据同时偏离真值；
- 7 个面板存在一个正确的辅助证据，但仲裁仍保留独立轨迹结果；
- 1 个面板存在两个正确的辅助计数证据，仍被保留的独立轨迹覆盖；
- 按方向分，过计数 24 个，欠计数 4 个。

Validation 共有 8 个计数错误面板：

- 6 个面板的所有计数证据同时偏离真值；
- 2 个面板同时存在图例 OCR 和 CV 色相的正确一致计数，但仍采用错误的独立轨迹；
- 过计数 5 个，欠计数 3 个。

按引擎拆分，Train 中 Lite 路径的 59 个面板有 51 个 Exact-K；Plottracer 路径的 28 个面板有 10 个 Exact-K；Foreground 路径的 3 个面板有 1 个 Exact-K。路径经过质量路由，不能把该差异直接解释为引擎因果收益。

### 3.1 被否决的仲裁规则

候选规则“图例 OCR 与 CV 色相一致时直接覆盖独立轨迹”在 Train 的 5 个触发面板中只修复 1 个、破坏 2 个原本正确的结果，另有 2 个仍然错误；Validation 虽修复 2 个，也破坏 1 个。这个规则不能泛化，本轮不采用，也不写入生产仲裁逻辑。

## 4. 过计数候选：横向覆盖率门禁

候选只使用曲线几何，不使用文件名、样本哈希、材料名或人工标签：

1. 曲线数少于 2 时跳过；
2. 计算每条曲线的 `x_span / plot_width`；
3. 删除覆盖率小于阈值的曲线，但至少保留 1 条；
4. 坐标或绘图区无法可靠读取时保留原曲线。

该规则针对的是已经进入输出的短横向碎片。它不会补回缺失曲线，也不会改变峰值、坐标标定或标签绑定。

### 4.1 Train 分组验证的阈值结果

下表使用图型保护后的离线复算口径。它只用于观察阈值平台；进入最终候选的是第 4.2 节真实冷缓存抽取链路结果。

| 阈值 | Train Exact-K | Train MAE | Train 过计数 | Validation Exact-K | Validation MAE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 无过滤 | 0.6889 | 0.3889 | 0.2667 | 0.6364 | 0.4545 |
| 0.30 | 0.7111 | 0.3667 | 0.2444 | 0.6364 | 0.4545 |
| 0.35 | 0.7111 | 0.3667 | 0.2444 | 0.6818 | 0.4091 |
| 0.40 | 0.7111 | 0.3667 | 0.2444 | 0.6818 | 0.4091 |
| 0.45 | 0.7333 | 0.3444 | 0.2222 | 0.6818 | 0.3636 |
| 0.50 | 0.7333 | 0.3444 | 0.2222 | 0.6818 | 0.3636 |
| 0.60 | 0.7556 | 0.3111 | 0.2000 | 0.6818 | 0.4091 |

`0.45–0.50` 是 Train 上的稳定平台。本轮建议值取平台下边界 `0.45`，以减少对真实局部曲线的潜在误删。Validation 只用于确认，不参与该建议值的选择。

### 4.2 0.45 候选的真实链路结果

该规则已接入 `extract_curves` 的共用过滤位置，会同时影响 Lite、Plottracer、证据融合后和 Foreground 输出。规则通过 `MATCURVS_ENABLE_EXPERIMENTAL_RULES=short_span_curve_filter` 或实验脚本的 `--experimental-rule short_span_curve_filter` 显式开启；不设置时保持原行为。

| Split | 指标 | 基线 | 实验规则 | 变化 |
| --- | --- | ---: | ---: | ---: |
| Train | Exact-K | 0.6889 | 0.7556 | +0.0667 |
| Train | MAE | 0.3889 | 0.3222 | -0.0667 |
| Train | 过计数率 | 0.2667 | 0.2000 | -0.0667 |
| Train | Panel LR@0.5 | 0.5963 | 0.6074 | +0.0111 |
| Train | Curve LR@0.5 | 0.6480 | 0.6531 | +0.0051 |
| Train | Mean IoU | 0.5271 | 0.5306 | +0.0035 |
| Validation | Exact-K | 0.6364 | 0.6818 | +0.0454 |
| Validation | MAE | 0.4545 | 0.3636 | -0.0909 |
| Validation | 过计数率 | 0.2273 | 0.1818 | -0.0455 |
| Validation | Panel LR@0.5 | 0.5598 | 0.5598 | 0 |
| Validation | Curve LR@0.5 | 0.5686 | 0.5686 | 0 |
| Validation | Mean IoU | 0.4949 | 0.4933 | -0.0017 |

Train 的 90 个面板全部完成，执行失败 0，P50/P95 为 `3.59s / 13.08s`。有 6 个面板发生变化，全部从过计数变为 Exact-K，未出现 Exact-K 回归：计数依次从 `2→1`、`7→6`、`3→2`、`2→1`、`2→1`、`4→3`。

Validation 的 22 个面板全部完成，执行失败 0，P50/P95 为 `3.77s / 15.84s`。有 2 个面板发生变化：Foreground 路径的 `2→1` 修复为 Exact-K，另一例从 `5→4` 仍为过计数。计数有所改善但 Mean IoU 略降，说明删除错误碎片不等于同时改善剩余轨迹的几何匹配。

延迟数据来自单机冷缓存运行，只用于本轮一致性检查，不作为稳定的性能基准。

### 4.3 Foreground 路径与图型保护

Foreground 在没有可复用 Lite bundle 时，过去拿不到绘图区宽度。现在只有在规则显式开启时才读取原图计算几何；规则关闭时不会增加原图解码开销。Foreground 的过滤记录也写入统一的顶层 `curve_fragment_filter`，保留原 `evidence_fusion` 字段用于兼容。Validation 审计中两条被拒 Foreground 候选的横向覆盖率分别为 `0.3408` 和 `0.4163`，均低于 `0.45`。

真实局部曲线天然可能较窄，因此当前规则明确跳过以下图型：

- `energy_curve`；
- `eis_spectrum`；
- `xps_deconvolution`。

对应回归测试确认这些图型不会被按横向跨度删除。该保护是按图型机制设置的，不表示三类图型已经获得充分统计验证。

## 5. Train/Validation 结论与风险

横向覆盖率过滤在真实冷缓存链路上减少了短碎片造成的过计数，且没有制造新的 Exact-K 回退。它仍有两个明确限制：

1. 规则只能删除已有候选，不能补回缺失曲线，因此不会解决欠计数。Train 中 16 个、Validation 中 5 个“所有计数证据一起错”的面板仍然存在。
2. 规则依赖 `figure_kind` 和绘图区几何；图型误判、漏检局部曲线或绘图区宽度不可靠时，收益和边界会变化。EIS、Energy 和 XPS 分峰已按图型保护，但其它局部放大图仍需真实覆盖。

Train/Validation 结果说明候选有可重复的计数收益，但是否晋级必须由预冻结后的一次性 Holdout 门禁决定。候选在门禁前保持实验开关，生产配置、模型和服务不变。

## 6. 一次性正式 Holdout 门禁

### 6.1 冻结和执行约束

正式评估前已冻结候选 `matcurvs-round2-short-span-v1`，冻结文件为
`data/reports/matcurvs_round2/span_filter_scoped_candidate_v1/candidate_freeze.json`。
冻结时绑定了 82 个源码文件、配置、6 个项目模型、外部 MatCurvs 源码、Plottracer 包、PaddleOCR 权重以及 Train/Validation 证据报告：

| 项目 | 值 |
| --- | --- |
| 候选规则 | `short_span_curve_filter`，阈值 `0.45`，默认关闭 |
| 图型保护 | `eis_spectrum`、`energy_curve`、`xps_deconvolution` |
| 冻结摘要 | `8b79e858ed831e06a56ac6c04b34e68b6f05c92382b3280f3729188d9933ded1` |
| 冻结文件 SHA-256 | `c15e71d3f77db673c6e3f1cdf6489e89d0852ebfcc730e9c5a54927678cf85a3` |
| 执行日期 | 2026-12-27，13:02:20–13:20:24 UTC |
| Holdout 规模 | 90 个面板、203 条曲线 |
| 执行方式 | 基线与候选分别使用独立空缓存，先基线后候选；只允许执行一次 |

门禁不会修改生产配置、模型或服务，也不会创建 Release Manifest。冻结时
`candidate_snapshot=true`、`release_manifest=false`、`release_ready=false`，
这些发布标记在所有结果中保持不变。

### 6.2 Holdout 结果

| 指标 | 基线 | 候选 | 变化 | 冻结门禁 |
| --- | ---: | ---: | ---: | --- |
| Exact-K | 0.7000 | 0.7222 | +0.0222 | 通过：提升 ≥ 0.02 |
| MAE | 0.4333 | 0.4222 | -0.0111 | **未通过**：降幅需 ≥ 0.02 |
| Within-1 | 0.8889 | 0.9000 | +0.0111 | 通过：不得下降 |
| Panel LR@0.5 | 0.6357 | 0.6385 | +0.0028 | 通过：下降不超过 0.01 |
| Curve-weighted LR@0.5 | 0.66995 | 0.66995 | 0 | 通过：下降不超过 0.01 |
| Mean matched IoU | 0.5578 | 0.5623 | +0.0045 | 通过：下降不超过 0.005 |
| P50 延迟 | 4.446s | 3.979s | -0.467s | 记录项 |
| P95 延迟 | 15.431s | 14.957s | -0.474s | 通过：增幅不超过 25% |
| 过计数率 | 0.2111 | 0.1778 | -0.0333 | 记录项 |
| 欠计数率 | 0.0889 | 0.1000 | +0.0111 | 记录项 |
| 执行失败、回退、复核率 | 0 | 0 | 0 | 通过 |

成对审查显示：相对基线，候选修复 3 个 Exact-K 面板，并引入 1 个 Exact-K 回归，净增 2 个。候选在 6 个面板上过滤了 7 条曲线，基线没有触发过滤。除 `mean_abs_error` 外，其余冻结门禁均通过；该指标实际改善 `0.0111`，未达到冻结门槛 `0.02`。

### 6.3 判定

门禁输出：

- `passed=false`
- `decision=retain_baseline`
- 进程退出码 `3`，用于表示门禁未通过
- 门禁报告 SHA-256：`1b5e5d6ee4345d82a704853cda700a505bd7c995447a7ac1e725514735d89c98`
- 一次性执行台账：`data/reports/matcurvs_round2/formal_holdout_execution_ledger/matcurvs-round2-short-span-v1.json`

候选没有晋级。生产保持原基线，`short_span_curve_filter` 保持默认关闭。Holdout 已经消费，不能根据本次结果调整阈值、放宽门槛、重训候选或重跑门禁；台账和既有输出不得删除或覆盖。

## 7. 本轮最终结论

本轮实验回答了横向覆盖率过滤能否降低端到端过计数：在 Train/Validation 和正式 Holdout 上，规则都改善了 Exact-K、Panel LR@0.5 和 Mean IoU；但 Holdout 的 MAE 降幅未达到预冻结门槛，并出现 1 个 Exact-K 回归。因此本轮不改变生产默认。

后续若继续优化，应使用新的候选版本和新的预注册实验，只基于 Train/Validation 选择规则；不得复用已消费的 Holdout 调参。`release_ready` 保持 `false`。

## 8. 复现与核验命令

运行无规则的基线：

```bash
"$PY" scripts/run_matcurvs_round2_baseline.py \
  --split validation \
  --output-dir data/reports/matcurvs_round2/baseline_val_v1 \
  --run-id round2_val_baseline_v1 --resume
```

运行显式开启横向覆盖率规则的 Train/Validation：

```bash
"$PY" scripts/run_matcurvs_round2_baseline.py \
  --split train \
  --output-dir data/reports/matcurvs_round2/integrated_span_filter_train_v3 \
  --run-id integrated_span_filter_train_v3 \
  --experimental-rule short_span_curve_filter --resume

"$PY" scripts/run_matcurvs_round2_baseline.py \
  --split validation \
  --output-dir data/reports/matcurvs_round2/integrated_span_filter_val_v3 \
  --run-id integrated_span_filter_val_v3 \
  --experimental-rule short_span_curve_filter --resume
```

复算离线阈值候选：

```bash
"$PY" scripts/evaluate_matcurvs_round2_span_filter.py \
  --train-baseline-dir data/reports/matcurvs_round2/baseline_train_v1 \
  --val-baseline-dir data/reports/matcurvs_round2/baseline_val_v1 \
  --candidate-threshold 0.45 \
  --output data/reports/matcurvs_round2/span_filter_scoped_candidate_v1/round2_span_filter_report.json
```

核验已生成的正式门禁产物：

```bash
"$PY" scripts/validate_evaluation_report.py \
  --input data/reports/matcurvs_round2/formal_holdout_gate_v1/baseline_evaluation_report.json --json

"$PY" scripts/validate_evaluation_report.py \
  --input data/reports/matcurvs_round2/formal_holdout_gate_v1/candidate_evaluation_report.json --json

"$PY" -m pytest -q agent/tests/test_matcurvs_round2_holdout_gate.py
```

正式门禁的历史调用为：

```bash
"$PY" scripts/run_matcurvs_round2_holdout_gate.py \
  --candidate-freeze data/reports/matcurvs_round2/span_filter_scoped_candidate_v1/candidate_freeze.json \
  --json
```

本地台账已经存在时，脚本会拒绝再次执行；这是单次门禁的预期行为。不要为复现而删除台账或输出目录。

## 9. 下一步

本轮到此停止。继续提高过计数和欠计数表现时，应从新的错误结构出发提出候选，先在 Train/Validation 上验证，再决定是否建立新的冻结版本和评估协议。当前规则不进入生产配置；`release_ready` 继续保持 `false`。
