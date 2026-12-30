# WP8 最终验收报告

- 生成时间：`2026-12-29T09:41:47Z`
- Git HEAD：`f2dc0b77d924e49d132d635d701bba7d9723b3c2`
- 工作区：dirty=True（历史未提交改动全部保留，本批次未执行 Git 写操作）
- 自动化回归：`107 passed`，returncode=0
- 安全扫描：release_security_check=True，secret_scan_findings=32
- Node 语法检查：True；Python 内存编译检查：True；git diff --check：True

## 阶段结论

| 阶段 | 状态 | 关键结论 |
| --- | --- | --- |
| WP8.1.3 | accepted_local_with_limits | Artifact 显式 Job 过滤、权限隔离与安全 blob |
| WP8.1.4 | accepted_local_with_limits | Trace 只读、脱敏、重试与 fallback 证据 |
| WP8.1.5 | accepted_local_with_limits | Review 只读查询与不可变 Revision |
| WP8.1.6 | accepted_local_with_limits | 第九个 Studio 入口与研究 Workbench 集成 |
| WP8.2 | verified_with_index_exception | Hybrid 真实执行；索引差 5 条 |
| WP8.3 | completed_real_local_with_limits | D01–D04 真实本地链路已记录，科学结论仍需复核 |
| WP8.4 | blocked | MACE 依赖、Manifest 登记、来源/许可和隔离运行未授权 |
| WP8.5 | accepted_local | 质量状态、动作、证据和传播规则已接入 |
| WP8.6 | accepted_local_with_external_blockers | 12 类故障注入通过；未启动真实服务栈 |

## 最终状态

- `wp8_batch_completed`: 本批次授权内的本地实施与验收已完成。
- `wp8_complete`: **false**，因为 WP8.4 MLIP 和真实服务链路仍被授权或依赖阻塞。
- `demo_ready`: **true_with_restrictions**；D01–D04 可进行本地受限演示。
- `release_ready`: **false**。
- `scientifically_verified`: **false**；没有独立人工真值 Holdout。

## 阻塞与下一步授权

- WP8.4 MLIP runtime and scientific validation blocked by missing MACE dependency, unregistered asset, and pending provenance/license authorization
- BM25 index has 14877 entries while dense index has 14872; index consistency is not verified
- No independent, authorized human-ground-truth Holdout
- API/Worker/browser live integration was not started under this authorization
- Materials Project/JARVIS/Starrydata2 production exposure remains blocked

需要单独授权后才能继续：

- service start/restart for live API and browser E2E
- isolated MACE-Torch environment and MLIP execution
- upstream MLIP source/license evidence and registration
- independent human ground-truth Holdout construction and execution

## 停止边界

WP8.6 已按授权完成本轮本地验收并停止。没有进入 WP9，没有创建正式 Release Manifest，没有部署，没有启动服务栈。
