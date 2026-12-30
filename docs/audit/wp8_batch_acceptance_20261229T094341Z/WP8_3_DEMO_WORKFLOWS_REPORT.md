# WP8.3 D01–D04 材料研究工作流实测

- D01 论文研究：真实 PDF 解出 13 页，Figure 3 定位到 1 个 Figure；配方草稿必须人工复核且未写入 ELN。
- D02 曲线数字化：复用本 WP8 会话内真实 MatCurvs/Plottracer 产物，状态 `degraded`、2 条曲线、坐标空间 `pixel`。
- D03 多源材料研究：MP、JARVIS、Starrydata2 在 `local_audit` 下均返回可审计记录，MP 检索 10 条、JARVIS 3 条、Starrydata2 3 条；production 探针被 fail-closed 阻断。
- D04 实验辅助：合成 Randles EIS 拟合状态 `ok`，GCD 容量 2000.0 mAh/g；缺电流/质量/时间时正确返回 `needs_review`。
- D04 人工审核链路：不可变 Revision 校验 `True`；隔离 ELN 记录、审批和读取状态为 `ok` / `ok` / `ok`。

## 边界

四条链路均使用真实代码与本地输入；D02 产物未达到完整坐标标定，D01 配方和所有结果仍需人工复核，不代表科学准确性已通过。
