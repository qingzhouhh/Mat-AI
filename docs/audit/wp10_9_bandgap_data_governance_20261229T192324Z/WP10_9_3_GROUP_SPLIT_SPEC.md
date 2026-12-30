# WP10.9.3 BandGap 化学体系分组切分规范

## 范围

- 输入只包含现有训练 parquet 的展开样本。
- 历史测试 parquet 只做只读审计，不参与分组、阈值调优或模型选择，也不被改名为 Holdout。
- 不下载或引入任何外部标签。

## 冻结参数

| 参数 | 值 |
|---|---|
| 分组键 | `chemical_system` |
| 主切分比例 | `{'train': 0.7, 'validation': 0.15, 'internal_test': 0.15}` |
| 分组 CV | `5` 折 |
| 随机种子 | `20261230` |
| 稀有体系阈值 | `< 5` 条 |
| 算法 | Sort chemical-system groups by descending sample count with a seeded SHA-256 tie-breaker; greedily assign each whole group to the slot with the lowest projected normalized sample fill, then closest projected target mean, with deterministic tie-breakers. |

## 硬性规则

1. 同一化学体系只属于一个主集合和一个 CV 折。
2. 相同精确化学式不得跨集合。
3. legacy mpid 在该数据中唯一，仍纳入重叠检查。
4. 内部测试集不是独立 Holdout，不能用于对外泛化声明。
5. 单样本/小体系很多，宏观按体系指标只能覆盖足够大的子集，并须报告覆盖率。

算法和参数如有变化，必须生成新版本 Manifest，不得静默修改已有分派。
