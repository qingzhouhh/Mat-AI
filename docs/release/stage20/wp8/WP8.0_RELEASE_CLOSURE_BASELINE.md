# WP8.0 发布收口基线报告

生成时间：`2026-12-29T07:06:06+00:00`

## 结论

- WP8.0 状态：`baseline_verified_release_blocked`。
- WP7 的正式判定保持不变：`demo_ready_with_restrictions`、`release_ready=false`。
- WP6 阻断共 18 项：3 项已解除，15 项保留。
- 未关闭阻断中，13 项阻断正式发布，1 项阻断核心 Agent 交付。
- 本轮未关闭任何阻断，也未创建正式 Release Manifest；进入 WP8 不代表正式发布授权。

现有 `mat-ai-change-codex-s20.md` 的规划止于 WP7。WP8.0 只做发布收口基线，把剩余问题转成可执行、可复核的关闭清单，不扩展产品功能。

## 来源一致性

- WP7 产物清单：16/16 个文件存在且 SHA-256 一致。
- 候选绑定：通过；候选仍为非正式、`release_manifest=false`、`release_ready=false`。
- 阻断计数：一致；源文件、WP7 报告和阻断矩阵没有丢失条目。
- 正式 Release Manifest：不存在。

## 未关闭阻断与 WP8 处理路径

| ID | 当前状态 | 优先级 | WP8 路径 | 关闭前必须取得 |
| --- | --- | --- | --- | --- |
| WP6_5-BLK-001 | open | P0 | 受控工程变更 | 把资产部署到批准的模型存储根；移除发布声明对仓库级外部符号链接的依赖；重新计算并登记批准摘要 |
| WP6_5-BLK-002 | open | P1 | 受控工程变更 | 确定唯一规范路径；更新 Manifest 与运行时定位器；重新核对摘要 |
| WP6_5-BLK-003 | external_dependency | P1 | 外部授权/许可 | 固定目录摘要规则；把批准树摘要绑定到固定 revision |
| WP6_5-BLK-004 | external_dependency | P0 | 外部授权/许可 | 保存上游 fixed-revision 许可证据；记录批准结论并绑定资产摘要 |
| WP6_5-BLK-005 | external_dependency | P1 | 外部授权/许可 | 补齐训练数据和 backbone 许可链；明确 checkpoint 再分发决定 |
| WP6_5-BLK-006 | deferred | P2 | 保持延期/排除 | 安装并审查两个模型，或继续把 rag 明确排除在当前发布声明之外 |
| WP6_5-BLK-007 | deferred | P2 | 保持延期/排除 | 取得匹配摘要的授权权重，或保持 official_matcurvs_reproduction 排除 |
| WP6_5-BLK-008 | open | P1 | 受控工程变更 | 把三个权重及配置摘要写入审核后的模型清单 |
| WP6_5-BLK-009 | external_dependency | P1 | 外部授权/许可 | 确认权重条款并绑定权重摘要；补充第三方声明 |
| WP6_5-BLK-011 | open | P0 | 受控工程变更 | 在受控环境按锁文件安装并重新验证运行时闭包 |
| WP6_5-BLK-014 | external_dependency | P1 | 独立科学验证 | 取得授权 Holdout 并按既定门禁评估；不得解锁或重跑现有 Holdout |
| WP6_5-BLK-015 | open | P0 | 正式发布门禁 | WP7 在批准环境下生成正式 Release Manifest 并通过完整性校验 |
| WP6_5-BLK-016 | open | P0 | 真实回滚验证 | 在隔离环境中使用真实发布制品执行并验证回滚 |
| WP6_5-BLK-017 | external_dependency | P0 | 外部授权/许可 | 保持 local_only，直到完成生产审批并绑定许可证据 |
| WP6_5-BLK-018 | open | P1 | 外部授权/许可 | 生成可随发布制品分发的第三方许可证与 NOTICE 包并校验哈希 |

## 工作流分布

- 受控工程变更：4 项。
- 外部授权/许可：6 项。
- 独立科学验证：1 项。
- 正式发布门禁：1 项。
- 保持延期/排除：2 项。
- 真实回滚验证：1 项。

## 当前发布判断

- 核心平台继续按 WP7 的有限制演示口径使用。
- 数据仍为 `local_audit`，未提升到生产访问。
- 模型、环境、许可、人工真值 Holdout 和真实回滚证据未在本轮改变。
- `release_ready=false`，正式发布保持阻断。

## 下一步与暂停点

WP8.1 及后续工作包没有在本次 WP8.0 基线中自动启动。后续如果继续，应先从行动清单中选取允许本地实施的工作包，并在实施前写明变更范围、影响、回滚和验收条件；外部许可、生产授权、真实回滚和独立人工真值仍必须由有权限的主体提供证据。

## 交付物

- `wp8_baseline.json`：来源摘要、WP7 一致性检查和当前发布判断。
- `wp8_blocker_action_plan.json`：每项未关闭阻断的处理路径、关闭条件和证据要求。
- `WP8.0_RELEASE_CLOSURE_BASELINE.md`：本报告。
- `wp8_artifact_manifest.json`：上述文件的大小与 SHA-256。

本阶段完成后暂停，等待人工确认 WP8.1 范围。未执行 Git add、commit、push、merge 或 tag，未创建正式 Release Manifest，未修改生产服务、数据库、模型权重、依赖环境或 MatCurvs Holdout。
