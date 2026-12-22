# MatCurvs Hold90 回归门槛与规则消融说明（2026-12-21）

这份文档回答三个问题：

1. 当前曲线提取结果与历史基线比，到底是升了还是降了；
2. 新加的遮挡桥接、相切身份、端点恢复、自动 K arbiter 等规则，在 Hold90 上是否真的运行过；
3. 哪些规则可以进入默认链路，哪些只能保留为特定路由能力，哪些还需要单独标注数据验证。

核心原则：**规则运行过但没有收益**，和**规则根本没有被触发**，是两件完全不同的事。

## 1. 锁定基线

Hold90 固定清单：

```text
/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1/leakage_clean_hold.txt
SHA256: 6d17ebb724cc471aaf1f5753dbf3b2fc8c1097bf908d26d8253c17612e7193af
```

锁定基线文件：

```text
eval/baselines/matcurvs_hold90_locked_baseline_v1.json
```

基线分成两条，不能混用：

- **v92 tracking/oracle-K 基线**：固定人工曲线数 K，用来评曲线结构、LR 和 IoU；
- **v93 auto-K 基线**：不提供 K，用来评自动曲线数准确率和平均绝对误差。

历史锁定值：

| 版本 | Mean IoU | Panel LR@0.5 / 0.6 / 0.7 | Curve-weighted LR@0.5 / 0.6 / 0.7 | Auto-K exact | Auto-K MAE |
| --- | ---: | --- | --- | ---: | ---: |
| v92，tracking/oracle-K | **0.564482** | **70.00% / 50.35% / 25.85%** | 71.43% / **53.69%** / **30.54%** | — | — |
| v93，auto-K | — | — | — | 55/90 = 61.11% | 0.6000 |

## 2. 本轮评测方式

本轮使用 `scripts/run_matcurvs_rule_ablation.py` 驱动
`scripts/evaluate_agent_hybrid_hold90.py`，对 90 个 panel 分 4 片并发执行：

- 每个 panel 的自动 K 和 oracle-K 分别使用独立空缓存目录；
- 同一 panel 的两种模式不共享缓存；
- `semantic_cache_hit` 在单次调用内部出现时，记为 `request_local_semantic_reuses`，不算历史缓存命中；
- 只有 `trajectory_cache_hit=0`、`preexisting_cache_panels=0` 且 90/90 隔离命名空间验证成功，才记 `cold_cache_verified=true`。

本轮临时报告：

```text
/tmp/matcurvs_ablation_instrumented_20261221/auto_k_current/merged.json
```

报告中的冷缓存校验结果：

```text
panels_evaluated                     90
panels_successful                    90
trajectory_cache_hits                0
preexisting_cache_panels             0
isolated_cache_namespaces_verified   90
cold_cache_verified                  true
request_local_semantic_reuses         90
```

`request_local_semantic_reuses=90` 表示冷启动请求在本次调用里写了一份新语义结果，后续阶段又从本请求自己的临时目录读回；它不是历史缓存。因此本次仍属于严格冷测。

## 3. 当前结果

### 3.1 自动 K：相对 v93 有净收益

| 指标 | v93 锁定基线 | 当前冷测 | 变化 |
| --- | ---: | ---: | ---: |
| Auto-K exact count | 55/90 = 61.11% | **63/90 = 70.00%** | +8 个 panel，+8.89pp |
| Auto-K MAE | 0.6000 | **0.4333** | -0.1667 |

当前自动 K 的曲线数来源分布：

```text
resolution source: independent_lite_tracks = 90
arbiter source:    independent_primary_confirmed = 90
arbiter evaluated: 90
arbiter overrides: 0
```

因此可以确认：

- 当前代码的自动 K 整条链路比 v93 快照好，锁定 v93 门槛通过；
- **这部分提升不能归因于 `auto_k_arbiter`**，因为 arbiter 没有任何一次覆盖主证据；
- 若单独做 `without_auto_k_arbiter`，按现有判据结果应相同，不能拿“当前 vs v93”的差值冒充 arbiter 单规则的收益。

### 3.2 曲线结构：仍低于 v92，不能整体晋升

当前 oracle-K 曲线结构结果：

| 指标 | v92 锁定基线 | 当前冷测 | 变化 |
| --- | ---: | ---: | ---: |
| Mean matched IoU | **0.564482** | 0.562073 | -0.002409 |
| Panel LR@0.5 | **70.00%** | 69.72% | -0.28pp |
| Panel LR@0.6 | **50.35%** | 49.57% | -0.78pp |
| Panel LR@0.7 | **25.85%** | 24.52% | -1.33pp |
| Curve-weighted LR@0.5 | 71.43% | **71.92%** | +0.49pp |
| Curve-weighted LR@0.6 | **53.69%** | 52.22% | -1.48pp |
| Curve-weighted LR@0.7 | **30.54%** | 29.06% | -1.48pp |

结论：当前版本只有 Curve-weighted LR@0.5 略高于 v92，其余核心结构指标低于锁定基线，**不满足整体晋升门槛**。

补充记录当前自动 K 的 range-aligned 指标（仅作结构一致性参考，不替代 v92 native 门槛）：

```text
range panel LR@0.5 / 0.6 / 0.7: 53.93% / 33.41% / 8.15%
range curve LR@0.5 / 0.6 / 0.7: 54.19% / 35.47% / 8.87%
range mean matched IoU:          0.504094
```

## 4. 规则真实触发统计

报告新增了 `tracking_rule_activity`，对每条输出曲线检查审计字段，而不是只看规则代码是否存在。

本轮结果：

| 规则 | 统计字段 | 触发次数 |
| --- | --- | ---: |
| 长遮挡桥接 | `occlusion_bridges` | 0 |
| 相切/交叉身份修复 | `tangent_repairs` | 0 |
| 端点恢复实际应用 | `endpoint_recovery_applied_curves` | 0 |
| 连接评分模型实际使用 | `connection_model_curves` | 0 |
| Hungarian 全局分配实际使用 | `global_cluster_assignment_curves` | 0 |
| 交叉共享簇 | `shared_assignment_curves` | 0 |
| 带规则活动的 panel 数 | `panels_with_activity` | 0 |
| 被检查曲线总数 | `curves` | 203 |

这说明这些规则在本轮 Hold90 上属于 **not exercised**，不是“运行了但没收益”。

原因不是规则函数被删除，而是路由边界：

- 上述规则主要接在 `mcp_servers/matcurvs_tool.py` 的 `_trace_mask_tracks()`，用于 Rietveld/颜色掩膜追踪；
- Hold90 当前实际来源是 `plottracer`、`matcurvs_lite`、`matcurvs_trained_foreground` 和少量 `plottracer+instance_router`；
- 这些 Hold90 结果没有进入 `_trace_mask_tracks()`，所以对应审计字段不会出现。

因此：

1. 不能根据本轮结果声称遮挡桥接、相切修复、端点恢复或连接评分提升了 Hold90；
2. 也不能因此判定它们无效；它们仍是 Rietveld/hybrid 专用能力，并有合成边界测试覆盖；
3. 如果以后要把这些能力用于 lite/plottracer 路线，必须先接入该路线，再做同代码 A/B，不能直接把 oracle-K 与自动 K 的差值当规则收益。

## 5. 本轮补强的审计逻辑

为了以后避免误判，本轮补齐了三类审计信息。

### 5.1 分配方法不再固定伪装成 Hungarian

`assign_clusters_to_tracks()` 现在明确返回实际路径：

- 启用规则：`method=hungarian_velocity_with_shared_crossing`；
- 消融关闭：`method=greedy_cluster_assignment`，并写 `ablation_path=greedy_cluster_assignment`；
- 空匹配：`method=none`。

`_trace_mask_tracks()` 将实际见过的方法写入：

```json
{
  "tracking_assignment": {
    "method": "hungarian_velocity_with_shared_crossing",
    "assignment_methods_seen": {
      "hungarian_velocity_with_shared_crossing": 120
    },
    "shared_assignment_used": true,
    "connection_model_used": true
  }
}
```

关闭规则时不会再把曲线标成 Hungarian；这样消融报告能区分“规则跑了”和“走了 fallback”。

### 5.2 自动 K 的“执行”和“实际覆盖”分开统计

`run_matcurvs_rule_ablation.py` 现在分别记录：

```text
evaluation_count   # arbiter 被调用了多少 panel
activation_count   # arbiter 实际 override 了多少 panel
override_count     # 同上，保留明确语义
```

非增益原因也细分为：

```text
rule_not_exercised_on_hold90          # 根本没有调用
arbiter_evaluated_without_override    # 调用了，但没有改变最终 K
activated_without_net_metric_gain     # 改变了 K，但整体指标没有净收益
```

### 5.3 曲线级活动进入汇总指标

`evaluate_agent_hybrid_hold90.py` 现在把下列字段写入每 panel 和全局指标：

```text
occlusion_bridge_curves
occlusion_bridges
tangent_repair_curves
tangent_repairs
endpoint_recovery_curves
endpoint_recovery_applied_curves
connection_model_curves
global_cluster_assignment_curves
shared_assignment_curves
assignment_methods
ablation_paths
```

这样即使规则对指标没有帮助，也能立即看出是“没触发”还是“触发后无收益”。

## 6. 保留规则与继续推进的判据

### 可以保留为现有特定路由能力

- `occlusion_bridging`
- `tangent_identity`
- `endpoint_recovery`
- `connection_scorer`
- `global_cluster_assignment`

它们目前不参与 Hold90 的实际路由，不应用 Hold90 指标宣传其收益；保留的前提是合成边界测试持续通过，且后续接入新路由时必须重新做全量回归。

### 暂不单独计算收益

- `auto_k_arbiter`：本轮 0 override，不做单独晋升声明；当前自动 K 提升记在当前整条链路上；
- `label_hungarian`：Hold90 没有稳定的 OCR 图例名到曲线的真值，必须使用单独的图例绑定标注集评估。

### 陡直缺口补密：已实现，但按门槛保持实验开关

2026-12-21 已实现通用规则 `steep_segment_densification`，并完成
`current` 与 `without_steep_segment_densification` 的完整 Hold90 冷缓存 A/B。
该规则只检查同一曲线相邻点形成的陡直缺口，只有同色/同前景像素证据能连成
受限路径时才补点；不做无证据线性插值，也不处理 marker-only、参考谱线或
Bragg 刻度。

本轮真实触发：

```text
checked curves:       203
applied curves:        78
densified gaps:       462
inserted points:     1716
```

主要指标：

| 指标 | 开启规则 | 关闭规则 | 差值 |
| --- | ---: | ---: | ---: |
| Native Mean IoU | **0.563961** | 0.562073 | +0.001888 |
| Native panel LR@0.5 | 69.72% | 69.72% | 0 |
| Native panel LR@0.6 | **50.69%** | 49.57% | +1.11pp |
| Native panel LR@0.7 | 24.48% | **24.52%** | -0.04pp |
| Native curve-weighted LR@0.6 | **52.71%** | 52.22% | +0.49pp |
| Native curve-weighted LR@0.7 | 28.57% | **29.06%** | -0.49pp |
| Range-aligned Mean IoU | **0.509551** | 0.507459 | +0.002092 |
| Range-aligned panel LR@0.5 / 0.6 / 0.7 | **59.15% / 36.00% / 9.63%** | 58.59% / 35.44% / 9.26% | 均提升 |

规则带来广泛的 IoU、LR@0.6 和 range-aligned 收益，但 native LR@0.7，
包括曲线加权口径，出现约 0.04–0.49pp 的小回退。按“有收益且核心指标不回退”
的既有门槛，自动结论为 `retain_rule=false`，当前结果也没有超过 locked v92
基线（Mean IoU 0.564482）。

因此该规则**不进入默认链路**，只作为显式实验能力保留：

```bash
export MATCURVS_ENABLE_EXPERIMENTAL_RULES=steep_segment_densification
```

默认运行时审计原因为 `experimental_disabled`，消融强制关闭时为
`ablation_disabled`。轨迹缓存指纹已纳入规则开关，实验开启后的缓存不会污染
默认关闭链路。用于消融的 `run_matcurvs_rule_ablation.py` 会在 `current`
中显式开启、在 `without_steep_segment_densification` 中显式关闭，保证复跑
仍是同代码 A/B。若后续要通过门槛重新调参，应继续使用通用证据约束并重跑
完整 90 张，不能用单图特判。

## 7. 复跑命令

### 运行带埋点的当前自动 K 全量冷测

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent

/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/run_matcurvs_rule_ablation.py \
  --output-dir /tmp/matcurvs_ablation_instrumented_20261221 \
  --profile auto_k_current \
  --shards 4 \
  --max-parallel 4 \
  --resume
```

### 查看完整消融计划

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/run_matcurvs_rule_ablation.py \
  --output-dir /tmp/matcurvs_ablation_smoke \
  --profile current \
  --profile without_occlusion_bridging \
  --profile without_tangent_identity \
  --profile without_global_cluster_assignment \
  --profile without_endpoint_recovery \
  --profile without_connection_scorer \
  --profile auto_k_current \
  --profile without_auto_k_arbiter \
  --shards 4 \
  --max-parallel 4 \
  --dry-run
```

### 运行定向测试

```bash
/root/autodl-tmp/local-llama/venv/bin/python -m pytest -q \
  agent/tests/test_steep_segment_densification.py \
  agent/tests/test_hold90_evaluation.py \
  agent/tests/test_matcurvs_regression_gate.py \
  agent/tests/test_curve_tracking_ablation_controls.py \
  agent/tests/test_curve_tracking_next_layer.py \
  agent/tests/test_curve_tracking_p0_p1_p2.py
```

## 8. 当前结论

1. 严格冷测有效，90/90 panel 成功，未命中历史缓存；
2. 当前自动 K 比 v93 好（70.00% vs 61.11%，MAE 0.4333 vs 0.60），但不能归功于 arbiter；
3. 当前曲线结构仍未超过 v92，不能把当前版本称为整体升级；
4. 遮挡桥接、相切修复、端点恢复、连接评分和 Hungarian 分配在 Hold90 上全部未触发，不能声称它们在此数据集上有收益；
5. 陡直缺口补密已在 90 张冷缓存 A/B 中产生普遍正收益，但 LR@0.7 有极小回退，因此默认关闭、仅允许显式实验开启；后续优化必须先修复该回退并重新通过完整门禁。
