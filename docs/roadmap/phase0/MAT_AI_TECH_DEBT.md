# Mat-AI 技术债与阻断

生成时间：`2026-12-30T01:21:25Z`

## P0

| ID | 问题 | 关闭条件 |
| --- | --- | --- |
| TD-01 | 缺跨项目统一 Material/Structure/Paper/Figure/Panel/Curve Registry 契约 | 复用 data_governance、materials_data_service 与 runtime/model_registry；补唯一标识、来源、单位、方法和权限绑定，禁止复制已有存储 |
| TD-02 | G7 未通过，无独立授权图像级真值 | 合法 Real-world 数据、逐图权利、独立验证协议；不得复用旧 Round 2 Holdout |
| TD-03 | 原生产 Dense 索引损坏且候选未晋级 | 授权范围内修复并绑定模型指纹；补独立 Relevance Gold，不拿标题派生查询冒充 Gold |
| TD-04 | BandGap 数据与训练阻断 | 处理许可、19 条待审标签、142 条不支持元素、He/Ne/Ar 缺失、独立评测集与可信结构配对 |
| TD-05 | G9 未通过，WP11 不允许 | 满足预注册独立评估、许可、泛化与候选门禁，不得事后降门槛 |
| TD-06 | MLIP 运行与科学验证阻断 | 登记 Manifest；闭合来源、revision、许可、MACE 隔离环境和物理一致性验证 |
| TD-07 | 实时服务栈未验收 | 单独授权后验证 API、Worker、MCP HTTP、Workbench、恢复、超时、降级与 Trace |
| TD-08 | 无 Release Manifest 与真实回滚 | 强制门禁关闭后创建 Manifest，执行真实隔离回滚并留证 |
| TD-09 | 外部数据无生产授权 | 取得组件级许可和项目审批；生产需完整 `service_exposure_approval` |

## P1

| ID | 问题 | 处理方向 |
| --- | --- | --- |
| TD-10 | Agent Core 与新增编排面并存 | 指定唯一入口，建立兼容迁移层和契约测试 |
| TD-11 | 独立 MCP 缺统一 trace_id | MCP 中间件传播 Trace |
| TD-12 | RAG Manifest 路径与配置根目录不一致 | 统一 Model Root 解析、优先级和指纹校验；不得改权重掩盖路径问题 |
| TD-13 | 模型准入分散在历史报告 | 建立单一模型状态表：implemented/runtime/scientific/candidate/production |
| TD-14 | 多个模型许可 UNVERIFIED | 逐模型记录来源、revision、许可和审批证据 |
| TD-15 | JARVIS/Starrydata2 子资源边界复杂 | 组件级建模，图片/标注/归档独立审查 |
| TD-16 | 历史测试可能被误报为当前验收 | 所有报告区分 implemented/tested/live/scientific/blocked/accepted |

不得通过改状态关闭 G7/G9，不得用 Synthetic、CSV agreement 或规则一致性替代 Human Gold Accuracy。
