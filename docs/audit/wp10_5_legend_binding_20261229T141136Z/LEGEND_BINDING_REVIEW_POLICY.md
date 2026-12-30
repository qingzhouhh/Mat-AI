# WP10.5 Legend Binding 人工复核策略

- 当前候选状态：`synthetic_domain_candidate_pending_human_review`。
- `needs_review`：给出了具体曲线候选，但证据只来自受控合成输入或颜色/线型启发式，必须由人工确认。
- `abstained`：没有稳定候选，或存在面板冲突、颜色歧义、线型冲突、图型未启用、swatch/曲线不可读等情况。
- 人工复核时先看 panel 和图例文字，再核对颜色、线型和标记符；不得根据颜色直接推断 Al、Fe、相组成、价态或样品身份。
- 修改结论必须走不可变 Revision，保留原候选、证据分数、弃权原因和 Reviewer ID。
- 本策略不修改 `model_promotion_allowed`、`release_ready` 或任何发布门禁。
