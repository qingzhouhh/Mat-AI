# Hold-90 严格冷缓存评测（2026-12-15）

## 1. 评测配置

```text
dataset: /root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1
hold: 90 panels / 203 GT curves
mode: --pixel-only
curve count: oracle curve count (评测路由/坐标提取，不混入 count 误差)
run_id: full_after_p1_recipe_fix_v1
cache: 独立空目录 full_after_p1_recipe_fix_v1_cold_cache
output: eval/agent_hybrid_hold90_20261215/full_after_p1_recipe_fix.json
```

本次运行没有复用历史缓存：`trajectory_cache_hit` 90/90 均为 false，确认是
严格冷启动结果。评测命令：

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/evaluate_agent_hybrid_hold90.py \
  --output eval/agent_hybrid_hold90_20261215/full_after_p1_recipe_fix.json \
  --run-id full_after_p1_recipe_fix_v1 \
  --pixel-only
```

## 2. 最终结果

| 指标 | 结果 |
| --- | --- |
| valid panels | 90 / 90 |
| errors | 0 |
| 曲线数准确率 | 100.0% |
| panel-mean LR0.5 | 46.41% |
| curve-weighted LR0.5 | 51.23% |
| mean matched IoU | 0.4225 |
| median panel latency | 5.079 s |
| mean panel latency | 5.781 s |
| total wall time | 520.7 s |
| trajectory cache hit | 0 / 90 |

坐标来源分布：

```text
axis_yolo_cpu                     61
annotation-like automatic axis    20
local_plot_area                    9
```

`tool_status=degraded` 为 90/90，原因是当前官方 MatCurvs checkpoint 不可用，
本次走 Plottracer/CPU axis 自动标定；这属于已知降级边界，不是服务报错。

## 3. 与严格冷基线对比

对比本轮最早严格冷测 `current_baseline_cold.json`：

| 指标 | 冷基线 | 修复后 | 变化 |
| --- | ---: | ---: | ---: |
| valid panels | 86 / 90 | 90 / 90 | +4 panels |
| curve count accuracy | 95.56% | 100.00% | +4.44 pt |
| panel-mean LR0.5 | 43.67% | 46.41% | +2.74 pt |
| curve-weighted LR0.5 | 46.80% | 51.23% | +4.43 pt |
| median latency | 5.775 s | 5.079 s | -12.1% |

冷基线中失败的 4 个 panel 的根因是系列名包含 `/`，导致 Plottracer 导出文件名
错误；本轮对系列名做路径安全化后，4 个 panel 均恢复。

## 4. 与历史基线的关系

历史文件 `eval/agent_hybrid_hold90_20261214/final_oracle_k_pixel_only_final.json`
记录的是较早运行环境：

```text
panel-mean LR0.5       47.89%
curve-weighted LR0.5   53.20%
exact K                100.00%
median latency         17.949 s
mean latency           18.621 s
```

本轮严格冷测相对历史数字低约 1.48 pt panel-mean / 1.97 pt curve-weighted，但
中位延迟从 17.95 s 降到 5.08 s（约 -71.7%）。两者不能只看一个总数就宣布“更好”
或“更差”：历史数字并非在相同空缓存条件下复现，且运行环境、OCR 常驻和缓存状态
不同。正确做法是保留两份结果，以严格冷测作为后续回归基线，并单独优化那部分
精度损失。

## 5. 结论

- 严格冷缓存下 90/90 有效，曲线数准确率 100%；
- 修复文件名安全化后，当前版本相比本轮冷基线明显改善；
- 本轮主要收益是稳定性与速度，精度仍需继续向历史 47.9% / 53.2% 对齐；
- 后续任何缓存、OCR、Plottracer、后处理修改都必须用新 run-id 重跑本评测，
  不能只看旧 trace 或热缓存结果。
