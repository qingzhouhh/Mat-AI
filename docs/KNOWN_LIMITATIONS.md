# 已知限制

WP7 的最终判定是 `demo_ready_with_restrictions`，不是正式发布通过。当前 `wp6_6_5_blocker_matrix.json` 保留 18 项阻断，其中 3 项已在 WP6.6 验证解除，仍有 15 项未关闭；15 项中有 13 项阻断正式发布，1 项阻断核心 Agent 平台交付。

## 当前最重要的阻断

1. **核心 Agent 环境偏差**：Agent CUDA 共享环境中的 `sse-starlette` 版本仍与锁文件不一致，原环境没有在 WP7 中被修改。
2. **正式发布资产未闭合**：模型路径仍存在仓库级外部符号链接和回退路径；部分模型摘要、许可、署名和 NOTICE 未进入正式发布包。
3. **生产数据未授权**：Materials Project、JARVIS、Starrydata2 仅允许 `local_audit` 查询，生产访问、训练和再分发审批未完成。
4. **没有独立人工真值 Holdout**：现有 MatCurvs Holdout 保持锁定且未被 WP7 使用；Starrydata2 数值曲线不能替代图像级人工真值。
5. **没有真实回滚验收**：隔离夹具和回滚计划不等于已完成真实版本切换、恢复和健康检查。
6. **没有正式 Release Manifest**：WP7 只生成非正式候选清单，`official=false`、`release_manifest=false`。

逐项状态、证据和关闭条件见 [WP6.6.5 阻断矩阵](release/stage20/wp6_model_dependencies/wp6_6_5_blocker_matrix.json) 和 [WP7 最终报告](release/stage20/wp7/WP7_FINAL_RELEASE_READINESS_REPORT.md)。

## 能力与科学边界

- **MatCurvs**：真实图像能够分类和提取曲线，但示例 XRD 计数置信度低；Stage 18 的两条真实曲线存在 `legend_binding_unconfirmed`，当前标为 `partially_implemented`。
- **PDF**：复杂复合 Figure 的 Panel 分割、矢量图和配方提取仍可能降级；本地论文不具再分发授权。
- **XRD**：理想运动学粉末谱不是 Rietveld 精修；物相工具只给候选排序和匹配证据。
- **EIS/GCD**：无频率轴的 EIS 只做 Nyquist 几何估计；GCD 全曲线积分不区分充放电支路，缺参数时必须返回 `needs_review`。
- **材料数据库**：`local_audit` 可读不等于生产授权；不同数据源版本、字段和单位不得静默合并。
- **文献检索**：本地静态快照检索不等于实时在线检索，也不等于完整综述。
- **模型**：WP6.6.3 记录 13 个登记模型、11 个权重存在、10 个受控推理通过、2 个可选资产缺失；科学准确率独立验证数为 0，profile 准入数为 0。
- **多模态模型**：项目模型 checkpoint 的目录摘要、明确许可、训练数据谱系和再分发决定仍未完整登记。

## WP7 没有重新验证的项目

- `actual_rollback_verified=false`。
- `clean_rebuild_verified=false`：WP7 未从空环境重新安装；WP6.6.2 的独立重建证据另列。
- `gpu_integrity_reverified=false`：WP7 未重新执行 GPU 完整性测试；WP6.6.3 的历史受控结果另列。
- `scientific_accuracy_independently_verified=false`：行为验收、规则自检和 Trace 不能替代领域专家或独立 Holdout。
- WP7 未下载模型或数据，未训练，未修改模型权重、生产配置、服务、数据库或 MatCurvs 数据划分。
