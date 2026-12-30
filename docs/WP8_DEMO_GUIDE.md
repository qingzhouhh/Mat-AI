# WP8 研究演示操作说明（D01–D04）

这里的四条演示链路都使用真实代码和本地输入。演示时要把“工具已完成”“结果可用”“科学结论已验证”分开说。

## D01 论文研究

输入一篇本地 PDF。依次调用：

1. `extract_pdf_document`：提取页文本、嵌入图片和文档指纹。
2. `find_pdf_figures`：按页定位 Figure、Caption、Panel。
3. `extract_pdf_recipe`：生成配方和实验条件草稿，并附带 ELN 预览。

演示时检查页数、源文件 SHA-256、Figure 数量和配方复核标记。配方草稿只供人工审核，不会自动写入 ELN。

## D02 曲线数字化

输入一张带多条曲线的 Figure Panel，调用 `extract_curves`，指定 `curve_count`，由 MatCurvs/Plottracer 输出曲线文件和 overlay 图。

演示时同时展示：

- 曲线条数、每条曲线点数和坐标空间；
- 横轴/纵轴校准状态；
- `degraded` 原因和 `review_required`；
- overlay 图与导出的 CSV/JSON。

如果坐标空间仍是 `pixel` 或校准置信度为 0，只能展示趋势，不能报告物理峰值或定量面积。

## D03 多源材料研究

在 `MATERIALS_DATA_ACCESS_MODE=local_audit` 下查询本地已审计数据：

- Materials Project：组成、带隙、密度等计算属性；
- JARVIS：二维/三维材料属性和数据来源；
- Starrydata2：实验样品与曲线元数据。

每条结果都要保留数据源、数据版本和 `local_audit_only` 提示。默认 `production` 模式必须 fail-closed；演示不能把本地审计数据说成已获生产或对外服务授权。

## D04 实验辅助

1. 用临时 EIS CSV 调用 `analyze_curve_file(task="eis_metrics")`。有频率轴时执行等效电路拟合；没有频率轴时只能给出 Nyquist 几何估计。
2. 用临时 GCD CSV 调用 `analyze_curve_file(task="gcd_metrics")`，并明确提供电流、活性物质质量、时间单位和电压单位。缺少这些参数时应返回 `needs_review`。
3. 将待复核结果写入临时 Review 数据库，记录人工决定，生成独立 corrected JSON 和不可变 Revision。父结果不得被覆盖。
4. 在临时 SQLite ELN 中记录实验和审批，确认幂等重放，不写生产 ELN。

## 演示结束时要展示的状态

- `degraded` 或 `needs_review`：明确保留限制，不改成“成功”。
- `live_service_verified=false`：没有启动 API、Worker 或浏览器时不要声称端到端在线演示已完成。
- `scientifically_verified=false`：没有独立人工真值 Holdout 时不要报告准确率或科学正确率。
