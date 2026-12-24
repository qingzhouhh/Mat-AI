# 曲线和标签的置信度怎么理解

结果里的 `confidence` 是工具给出的可靠性分数，不是统计概率。不同字段来自不同步骤，不能互相替代。

## 字段定义

| 字段 | 怎么得到 | 表示什么 |
| --- | --- | --- |
| `calibration.x_quality.confidence` | x 轴刻度 OCR、线性拟合残差和单调性 | 当前横轴换算到物理坐标的可靠性 |
| `calibration.y_quality.confidence` | y 轴数字刻度 | 没有数值刻度时为 `0` |
| `curves[].confidence` | 曲线追踪引擎 | 曲线路径提取质量；fallback 引擎可能使用固定基准分 |
| `series_bindings[].ocr_confidence` | RapidOCR | 曲线旁样品文字的识别分数 |
| `series_bindings[].binding_confidence` | OCR 分数和文字到曲线的垂直距离 | 样品名是否绑定到正确曲线 |
| `phase_legend[].confidence` | RapidOCR | 物相图例文字的识别分数，不代表物相匹配置信度 |
| `peaks[].detection_confidence` | 峰 prominence、曲线追踪分数 | 峰是否真实存在的启发式分数 |

样品名绑定分数使用：

```text
0.65 × OCR confidence
+ 0.35 × vertical_proximity
```

`vertical_proximity` 根据文字框中心到曲线中位高度的距离计算。分数低于 `0.65` 时，建议人工复核；找不到可靠候选时使用 `curve_1`、`curve_2` 这类中性名称，不把 `☆`、`◇` 等物相符号当成样品名。

峰检测分数使用：

```text
0.45
+ 0.45 × normalized_prominence
+ 0.10 × curve_trace_confidence
```

这个分数只说明峰在已提取曲线上有多明显，不包含物相匹配。物相判断还需要：

- 至少 2–3 个参考峰共同匹配；
- 允许全局 `2θ` 偏移并按整条谱图估计；
- 重叠峰保留多个候选物相，不强行归一为单一物相。

## 一组实际结果

以 `8175bfa3..._2.jpg` 这张 XRD 图为例：

- 三条曲线样品名：`SnO2@TiO2/GNRs`、`SnO2@TiO2`、`SnO2`
- 样品名绑定分数：`0.7281`、`0.7300`、`0.7397`
- 平均标签绑定分数：`0.7326`
- x 轴标定分数：`0.9255`
- 曲线追踪平均分数：`0.80`
- 平均峰检测分数：约 `0.73`
- `SnO2` 与 `TiO2` 物相图例 OCR 分数：`0.8507`、`0.7298`
- y 轴无数字刻度，y 轴标定置信度为 `0`

## 缓存规则

轨迹缓存会记录语义处理版本。修改标签分类、置信度或峰后处理时，要同时更新 `SEMANTIC_VERSION`，避免继续返回旧规则生成的标签。
