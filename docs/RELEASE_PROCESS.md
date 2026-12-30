# 发布流程

Mat-AI 的发布评估分成“候选冻结 → 门禁复核 → 能力与演示 → 回归 → 判定”五步。每一步只绑定真实文件、SHA-256 和证据，不通过修改状态来关闭门禁。

## 1. 冻结非正式候选

`Stage 20 WP7.1` 把当前 Git HEAD、工作区状态、源码、模型、数据、依赖、服务配置、验证报告和回滚前提写入候选清单：

- `candidate_kind=release_candidate`
- `official=false`
- `release_manifest=false`
- `release_ready=false`

候选清单保存在 `docs/release/stage20/wp7/wp7_release_candidate_manifest.json`，不会写成 `data/release_manifest.json`。

## 2. 重新运行 Stage 8 三项门禁

WP7.2 重新检查：

- `current_release_audit`：工作区、候选资产、模型/数据指纹和证据绑定；
- `evidence_fusion_live_holdout`：独立授权人工真值 Holdout；
- `rollback_validation`：真实版本切换、恢复和健康检查。

门禁报告与 WP2 旧报告分开保存。工作区未提交、没有正式 Manifest、缺少独立 Holdout 或真实回滚时，门禁保持未关闭。

## 3. 验收核心能力与演示

WP7.3 检查 12 项核心能力，区分真实实现、部分实现、Mock、缺失和需要在线数据/模型。WP7.4 复用现有框架验证四类演示，不新建 Demo Agent。能力通过和演示通过只表示当前行为可复现，不表示科学准确率或生产授权通过。

## 4. 最终回归

WP7.6 至少保存以下命令的结果：

- 完整测试集；
- Python 编译检查；
- `scripts/release_security_check.py`；
- `scripts/scan_secrets.py`；
- `git diff --check`；
- 独立 stdio MCP 客户端演示。

回归结果写入 `wp7_final_regression.json`，每项记录退出码、耗时、输出 SHA-256 和脱敏后的输出尾部。

## 5. 最终判定

WP7.7 只允许三种结论：

| 结论 | 含义 |
| --- | --- |
| `release_ready` | 全部门禁、许可、独立验证和正式 Manifest 均已通过；当前不满足 |
| `demo_ready_with_restrictions` | 核心平台和四类演示可按明确边界使用，但正式发布仍被阻断；当前结论 |
| `blocked` | 核心环境、工具、演示或回归失败，不能可靠交付 |

当前同时输出四层状态：核心平台可演示、四类演示通过但带边界、内部研究使用受限、正式生产发布 blocked。

## 正式发布的关闭条件

只有同时满足以下条件，才允许创建正式 `data/release_manifest.json`：

1. 源码在工作区干净、已提交且可复现的候选版本上完成全部回归。
2. 模型路径、摘要、许可、训练数据谱系、署名和 NOTICE 完整批准。
3. 三个材料数据源的用途、生产访问和再分发权限完成审批。
4. 独立、授权、锁定的图像级人工真值 Holdout 已完成评估。
5. 真实回滚已在隔离目标环境完成切换、恢复和健康检查。
6. `sse-starlette` 环境偏差和 SDK 兼容性问题在受控环境中验证关闭。
7. 人工审核批准正式 Manifest；不能用脚本把 `release_ready` 直接改成 `true`。

## 重跑规则

已有验收报告默认拒绝覆盖。需要复核时使用新的输出目录：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp7_release_evaluation.py \
  --output-dir docs/release/stage20/wp7_recheck --json
```

WP7 不执行 Git add、commit、push、merge 或 tag，不修改历史 Stage 1–20 报告，不创建正式 Release Manifest。
