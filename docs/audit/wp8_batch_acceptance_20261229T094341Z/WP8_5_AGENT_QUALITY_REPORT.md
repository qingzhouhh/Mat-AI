# WP8.5 Agent Quality Contract 验收

- 质量状态显式为 `verified`、`degraded`、`needs_review`、`failed`。
- 动作显式为 `continue`、`degrade`、`needs_review`、`retry`、`fail`。
- 跨工具聚合取最严重状态，后续成功不能覆盖前序降级或失败。
- `needs_review` 与 `failed` 禁止作为确定性结论继续传递；重试耗尽后返回 fail。
- 契约只描述执行质量、证据充分性与限制，不把模型推理成功当作科学正确。

## 边界

质量契约已接入 AgentTaskVerifier，并通过单元与集成回归；科学结论仍须专家和独立证据确认。
