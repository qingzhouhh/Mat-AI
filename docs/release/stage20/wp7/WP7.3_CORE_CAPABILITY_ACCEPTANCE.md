# WP7.3 核心平台功能验收

本报告汇总真实本地工具探针与 Stage 18 端到端证据。状态表示当前实现程度，不把契约测试等同于科学准确率或生产授权。

- 结论：`verified_with_explicit_boundaries`
- 能力总数：12
- `implemented_real`：11
- `partially_implemented`：1
- 实时探针通过的能力项：12/12
- 核心平台可演示：是
- 科学准确率已验证：否
- 生产数据暴露已验证：否

## 能力矩阵

| 能力 | 状态 | 探针 | 关键证据 |
| --- | --- | --- | --- |
| Agent Orchestrator (`agent_orchestrator`) | `implemented_real` | 是 | plan_valid=True |
| MCP (`mcp`) | `implemented_real` | 是 | 7 servers / 44 tools |
| PDF (`pdf`) | `implemented_real` | 是 | 13 pages |
| MatCurvs (`matcurvs`) | `partially_implemented` | 是 | count=1, confidence=0.1 |
| 曲线分析 (`curve_analysis`) | `implemented_real` | 是 | — |
| XRD (`xrd`) | `implemented_real` | 是 | — |
| EIS/GCD (`eis_gcd`) | `implemented_real` | 是 | — |
| Materials DB (`materials_db`) | `implemented_real` | 是 | production_fail_closed=True |
| Literature (`literature`) | `implemented_real` | 是 | result_count=2 |
| ELN/Review (`eln_review`) | `implemented_real` | 是 | approval=ok |
| Job (`job`) | `implemented_real` | 是 | job_ok=True |
| Trace (`trace`) | `implemented_real` | 是 | trace_ok=True |

## 边界

- **Agent Orchestrator**：实时探针用确定性规划替身验证规划、校验、执行和 Trace 组件。
- **Agent Orchestrator**：自然语言规划依据 WP6.6.3 的真实模型推理记录；WP7 未重新执行 GPU 推理验收。
- **MCP**：工具发现与注册核对使用真实 MCP Server 对象；独立 stdio 协议由 WP7.6 回归命令验证。
- **PDF**：真实 PDF 提取成功；复杂复合 Figure 的 Panel 分割和配方提取仍可能降级。
- **PDF**：本地论文只用于内部复核，不能再分发。
- **MatCurvs**：真实图像可以分类并提取曲线，但示例 XRD 计数置信度低，结果明确标记 degraded。
- **MatCurvs**：Stage 18 的真实 Panel 提取返回两条曲线，但 legend_binding_unconfirmed，不能据此声称图例绑定或科学精度已验收。
- **曲线分析**：峰位、FWHM、面积和拉曼 ID/IG 依赖采样密度、基线与显式参数。
- **曲线分析**：归一化强度和比例只作曲线内部比较，不替代原始谱图或精修。
- **XRD**：XRD 计算为已知结构的理想运动学粉末谱，不是 Rietveld 精修。
- **XRD**：物相筛查只返回候选排序和匹配证据，不保证唯一物相。
- **EIS/GCD**：没有频率轴时 EIS 只给 Nyquist 几何估计 Rs 和 Rct，不等同于等效电路拟合。
- **EIS/GCD**：GCD 全曲线积分不等于可逆比容量；缺少电流、质量、时间或电压单位时返回 needs_review。
- **EIS/GCD**：显式时间/电压单位参与计算，但当前结果契约仍保留 unknown_x_unit/unknown_y_unit 展示字段，使用方需以显式输入为准并人工复核。
- **Materials DB**：MP、JARVIS 和 Starrydata2 仅在 local_audit 模式可读。
- **Materials DB**：production 模式保持 fail-closed；这不代表已获得生产访问、训练或再分发授权。
- **Literature**：本探针只验证本地静态文献快照，不声称检索实时在线结果。
- **Literature**：检索命中是为人工核验提供证据位置，不等于完整综述或科学结论确认。
- **ELN/Review**：ELN 探针使用临时 SQLite 数据库，不修改生产 ELN。
- **ELN/Review**：人工复核和修订产物能落盘，但不代表科学正确性已经由领域专家确认。
- **Job**：任务恢复在临时 SQLite 数据库中验收，不涉及生产队列。
- **Job**：验收覆盖幂等、冲突、取消、租约恢复和重试上限，不构成高并发或长时间压测。
- **Trace**：Trace 证明调用、输入输出摘要、状态和错误可追溯，不证明模型答案科学正确。
- **Trace**：临时 Trace 在探针结束后删除，不会写入生产数据库。

- 本报告不改变数据权限、模型权重、生产服务、数据库或 MatCurvs Holdout。
- 状态 `partially_implemented` 和降级信息必须随演示结果一起展示。
