# WP10.10.7 结构候选证据分级报告

- 标签样本：`17073`
- 唯一候选结构：`28013`
- verified：`0`
- candidate：`13190`
- ambiguous：`3777`
- unmatched：`106`
- rejected：`0`

所有公式匹配均保留为候选证据，未自动选取第一个结构。当前唯一可追溯结构身份证据来自名为 `summary.jsonl` 的嵌入结构记录，因此保留原始记录摘要与坐标指纹；没有独立 CIF 文件链，`structure_file` 与 `structure_file_sha256` 保持为空。

verified 数量由实际样本证据重新统计，未预设正数。由于 legacy 数字 mpid 与本地 `mp-*` ID 无精确交集、计算方法未记录、许可未批准且缺少人工证据审核，当前 verified 为 0，正式结构训练导入一律禁止。

候选结构目录及摘要见 `WP10_10_7_STRUCTURE_CANDIDATE_CATALOG.jsonl`；样本关联见 `WP10_10_7_STRUCTURE_LINK_MANIFEST.jsonl`。读取错误数为 `0`，未把读取失败结构计为候选或 verified。
