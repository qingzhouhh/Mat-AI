# WP10.9.2 BandGap 元素特征治理审计

生成时间：`2026-12-29T19:23:28+00:00`。共享旧特征实现保持不变，治理规则在独立模块中 fail-closed。

## 旧管线问题

- 旧 `ELEM` 不覆盖全部 118 元素；不支持元素不会进入均值/标准差，却仍被计入 `element_count` 和 `total_atoms`。
- He/Ne/Ar 的旧表值 0.0 被静默替换为 2.0；这是具有物理含义的默认值，不能作为治理模式依据。Kr/Xe 在旧表中有有限值，另行保留但不与缺失值替换混为一谈。
- 当前 11 维向量不包含原子半径，原表也不提供原子半径；本审计明确记录为 `missing`，不编造默认值。

## 元素状态

- 支持元素：`85`；不支持元素：`33`。
- 显式状态：`supported`、`unsupported`、`missing`、`not_applicable`。
- 治理模式对不支持元素返回 `unsupported`，对稀有气体电负性返回 `not_applicable`，均不生成 11 维数值向量。

## 现有数据影响

| 集合 | 样本数 | 不支持元素行 | He/Ne/Ar 缺失 EN 行 | 全部稀有气体行 | 旧 11 维可用行 |
|---|---:|---:|---:|---:|---:|
| train | 13658 | 116 | 2 | 56 | 13540 |
| historical_test | 3415 | 26 | 1 | 13 | 3388 |

## 测试证据

- `legacy_supported_formula_reproduces_exactly`: passed
- `unsupported_element_fails_closed`: passed
- `noble_gas_electronegativity_does_not_use_silent_default`: passed
- `status_vocabulary_distinguishes_governance_states`: passed
- `atomic_radius_missing_is_explicit`: passed

结论：元素支持规范已明确并可 fail-closed，但现有训练数据仍包含不支持元素和无法按当前特征域处理的稀有气体，因此训练特征门禁失败。
