# WP10.7.2 独立 Relevance Benchmark 规范

- 候选查询：`93 / 100`。
- 状态：`partial_pending_human_review`。
- 相关性等级：3 直接支持、2 高度相关、1 背景、0 无关或条件冲突。
- 所有记录当前 `review_status=pending`；自动推导仅写入 `auto_suggestion`，不是 Gold。
- 以 `paper_group_id` 划分 Train/Validation/Test；当前划分仅为待审暂定。
- 历史 12 条 Controlled Reference 单列保留，不混入人工 Gold 统计。
