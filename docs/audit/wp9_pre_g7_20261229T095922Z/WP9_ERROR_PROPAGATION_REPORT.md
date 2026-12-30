# WP9.5 历史错误传播分析

- 来源：既有的 Stage 1 MatCurvs 锁定基线只读分析。
- 历史 Holdout 已被 Round 2 消耗，本报告不重新执行评测，也不调整任何阈值。

## 已确认的历史观察

- Auto-K 精确计数面板：`55` / `90`；计数错误面板：`35`。
- Auto-K 整体 Panel LR@0.5=`0.6051851851851852`，Mean matched IoU=`0.543863815436916`。
- Oracle-K 整体 Panel LR@0.5=`0.7`，Mean matched IoU=`0.5644822376465753`。
- 精确计数与错计数的 Panel LR@0.5 差值：`0.44329004329004335`。

## 计数方向

| 方向 | 面板数 | Panel LR@0.5 | 零匹配面板 |
| --- | ---: | ---: | ---: |
| exact | 55 | 0.7775757575757576 | 8 |
| over | 27 | 0.308641975308642 | 17 |
| under | 8 | 0.42083333333333334 | 1 |

## WP10 优先顺序建议

1. 先在 Validation 上验证降低 Auto-K 过计数的通用方法。
2. 对 Lite 与 Plottracer 做相同 Validation 面板的配对比较，拆开路由差异与算法差异。
3. 增加 Instance Router 的受控 Validation 覆盖后再判断净收益。
4. 对 Evidence Fusion 做同路径开/关消融，不只看触发次数。
5. 在新的独立 Gold Dataset 冻结后，再判断这些改动是否真正提高科学有效率。
