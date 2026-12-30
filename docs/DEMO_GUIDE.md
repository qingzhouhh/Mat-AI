# 演示指南

WP7 的四类演示全部复用现有 Agent、工具和产物框架，没有单独的 Demo Agent。演示输入来自本地公开样例、仓库测试夹具或本地归档数据；所有数值和降级原因都以工具返回为准。

## 准备

- 按 [部署与启动](DEPLOYMENT.md) 启动本地服务，或直接运行进程内 WP7 探针。
- 本地论文：`data/papers/P06_Wang2017_STAM_Li-ion结构性能关系.pdf`。
- 图表样例：`examples/sample_data/02_xrd_pattern.png`、`08_calibrated_peak_curve.csv`、`09_raman_id_ig_demo.csv`。
- 演示 B 的本地审计探针需要显式使用 `local_audit`；运行时默认仍为 `production`。不要把本地审计模式或探针结果当作生产暴露、训练或再分发授权。

## 演示 A：论文到实验曲线

输入：上传本地材料论文，要求：

```text
概述论文，提取 Figure、Caption 和 Panel，并对可分析 Panel 提取曲线，保留坐标空间、产物和降级原因。
```

当前可复现结果来自 Stage 18 的两条真实链路：

1. 13 页论文解析，得到 7 个 Figure、12 个 Panel、12 个线图 Panel 和 7 条 Caption。
2. 选中 `p4_f3`，MatCurvs 提取 2 条曲线，坐标空间为 `real`，生成 2 份 CSV、2 份 XLSX、JSON 和 overlay，共 6 个曲线产物。
3. 曲线提取保持 `degraded`，原因是 `legend_binding_unconfirmed`；论文配方提取也为降级结果。

讲解重点：多模态输入、PDF → Panel → MatCurvs 链路、真实产物、Trace，以及为什么降级状态不能删掉。论文只用于本地内部复核，不能再分发。

## 演示 B：材料性质查询与证据比较

输入示例：

```text
解析 Si，查询 Materials Project 中的带隙和密度；查询 JARVIS 中的 TiO2；查询 Starrydata2 中的 Li|S 曲线，并注明数据源、版本、单位和访问边界。
```

实际探针会验证：

- 材料实体解析和 MP、JARVIS、Starrydata2 本地查询成功；
- 返回记录包含来源、版本、单位和 Registry/访问状态；
- 切换到 `production` 模式后返回 `materials_data_access_blocked`。

讲解重点：实体解析、多源证据、字段和单位边界、生产访问 fail-closed。来源之间不一致或缺失的字段不得静默补齐。

## 演示 C：电化学曲线分析

先使用一组确定的 Nyquist 几何点：

```csv
x,y
1,-2
5,-1
10,1
20,5
40,8
60,2
70,-2
```

再使用 GCD 点及显式条件：

```csv
x,y
0,3.0
0.5,3.5
1.0,4.0
```

条件为 `current_a=1.0`、`sample_mass_g=1.0`、`time_unit=h`、`voltage_unit=V`。

当前工具结果为：

- EIS 给出 Nyquist 几何交点 7.5 Ω 和 65.0 Ω，估计 `Rs=7.5 Ω`、`Rct≈57.5 Ω`，并明确标记 `nyquist_geometry_only=true`。
- GCD 全曲线积分给出 `specific_capacity_mAh_g=1000`、`energy_density_Wh_kg=3500`，同时提示未区分充放电支路。

讲解重点：确定性计算、单位和条件、结果契约，以及为什么 EIS 几何估计不能叫作等效电路拟合。结果契约中的通用单位展示字段目前仍可能显示 `unknown_x_unit`/`unknown_y_unit`，实际计算参数应以显式输入为准并人工复核。

## 演示 D：异常任务与人工复核

输入示例：

```text
分析这条 GCD 曲线并给出比容量，但不提供电流、活性物质质量、时间单位和电压单位。
```

预期结果：

- 返回 `needs_review`，契约状态为 `insufficient_input`；
- 不生成比容量或能量密度数字；
- Trace 保留缺失参数和错误原因。

配套复核结果来自 Stage 18 和隔离 ELN 探针：任务恢复了幂等、冲突、取消、租约和重试上限行为；人工复核后生成修订产物；ELN 创建、审批、读取和搜索均在临时数据库完成。

讲解重点：系统在证据不足时停止推断，给出可操作的人工复核入口，而不是补默认值。

## 证据位置

- 完整演示结果：`docs/release/stage20/wp7/wp7_demo_acceptance.json`
- 完整 WP7 验收：`docs/release/stage20/wp7/WP7_FINAL_RELEASE_READINESS_REPORT.md`
- 真实七链路证据：`data/reports/wp7/stage18/`
- 结果契约：`docs/MATERIALS_ANALYSIS_CONTRACT.md`
