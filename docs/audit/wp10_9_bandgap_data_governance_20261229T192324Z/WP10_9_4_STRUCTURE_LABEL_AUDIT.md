# WP10.9.4 BandGap Structure–Label Pairing 审计

生成时间：`2026-12-29T19:23:28+00:00`。本阶段只读已有 MP Summary 索引、summary 快照和 JARVIS 缓存。

## 关联结果

- 本地 MP Summary：`163211` 条，全部 material_id 都采用 `mp-*` 前缀：`163211`。
- MP 记录内 provider license marker 计数：`{'BY-C': 28013}`；它只是提供方元数据，不是训练授权。
- BandGap legacy 数字 mpid：`17073` 个；与 `mp-*` 的精确交集为 `0`。
- 唯一化学式 `17070` 个，其中 `106` 个在本机 MP 中未找到。
- 多结构歧义化学式 `3774` 个，单化学式最多有 `325` 个结构候选。
- 配对状态：`{'ambiguous_formula_match': 3777, 'formula_only_unverified': 13190, 'unmatched': 106}`；`verified_structure_match` 为 `0`。
- 单结构公式候选也标为 `formula_only_unverified`，因为化学式不能证明 legacy 标签与本地结构的身份一致。

## JARVIS

- 缓存记录 `75993` 条，functional 分布 `{'OptB88vdW': 75993}`。
- 有限 OptB88vdW band gap 记录 `75993` 条。
- JARVIS reference 中有 `49942` 个 `mp-*` 引用，与本地 MP `mp-*` 精确匹配 `0` 条；另有 `7` 个数字引用碰巧与 legacy 数字 mpid 相同。即使结构引用相同，也不能证明目标计算口径一致。
- JARVIS 使用 OptB88vdW，现有 BandGap 标签计算方法未记录，因此两者标记为 `incompatible_calculation_method`，不得混入同一训练标签。

## 边界

- 未下载外部数据，未修改模型或标签。
- 没有可信、唯一、可追溯的结构-标签配对；structure-aware 数据门禁保持阻断。
