# Mat-AI 最新本地服务 12 任务域逐项验证报告

生成时间：2026-12-30T03:56:58Z  
仓库：`/root/autodl-tmp/mat-ai/projects/material-agent`  
分支与 HEAD：`main` / `f2dc0b77d924e49d132d635d701bba7d9723b3c2`

## 1. 结论摘要

最新本地服务栈已启动并保持就绪，7 个 MCP Server 与 44 个工具全部可发现。本次实际调用了 12 个任务域，其中：

- `POST /health` 返回 `ok`，`GET /ready` 返回 `ready=true`；chat、OCR、Plottracer、vision、MCP 均为 `ok`，GPU 完整性为 `passed`。
- 晶体结构、受控曲线分析、受控 EIS/GCD 计算、合成图表计数和曲线像素追踪等链路取得真实证据。
- 仍存在 4 个现场可见问题：非法化学式尾随字符未被拒绝、语料外检索未拒答、自动曲线坐标校准失败、Job 与 Artifact 关联未落地。
- 本轮没有任何任务域达到“科学准确性验证通过”；全部结果不得据此标记为 `release_ready` 或 `production_ready`。

## 2. 运行环境与保护边界

服务进程：`agent-api`、4 个 Worker、`llama-server`、7 个 MCP Server、`ocr-paddle`、`plottracer` 全部运行。

MCP 实测：

| Server | 端口 | 工具数 | 状态 |
|---|---:|---:|---|
| materials-calc | 8103 | 13 | ok |
| document | 8104 | 10 | ok |
| matcurvs | 8105 | 6 | ok |
| literature | 8106 | 2 | ok |
| property | 8107 | 6 | ok |
| structure | 8108 | 3 | ok |
| eln | 8109 | 4 | ok |

受保护资产指纹：

| 资产 | 验证前 SHA-256 | 验证后 SHA-256 | 结果 |
|---|---|---|---|
| `config.json` | `a05df3...718dd4` | `a05df3...718dd4` | 未变 |
| `data/eln/materials_agent.db` | `e6a9c6...978f54` | `e6a9c6...978f54` | 未变 |
| `data/reviews/materials_review.db` | `de25d0...e90587` | `de25d0...e90587` | 未变 |
| `data/jobs/agent_jobs.db` | `5cd54c...661007` | `449681...1a93` | 预期变化，新增 3 个成功验证 Job |

Job DB 状态从 `cancelled=69, failed=552, succeeded=1428` 变为 `cancelled=69, failed=552, succeeded=1431`。本轮未修改代码，未执行 Git 写操作，未修改共享环境、模型权重、MatCurvs Holdout、生产 ELN 或 Review 数据库。

## 3. 12 任务域逐项结果

| # | 任务域 | 本轮状态 | 真实执行结果 | 限制或问题 |
|---:|---|---|---|---|
| 1 | 文献处理 | 部分通过 | `extract_pdf_document` 解析 P06 论文：13 页、8 张嵌入图；`find_pdf_figures` 找到 7 个图、12 个 panel 候选 | 未发现表格抽取工具；panel 分割/分类是启发式结果，无人工 Panel Gold |
| 2 | 文献检索 | 部分通过 | 14,877 条索引；BM25 + Dense + RRF + BGE rerank 全链路执行，返回 3 条带存在来源路径的结果 | 语料外查询“火星土壤超导机制 量子纠缠”仍返回 5 条无关结果；无人工 Relevance Gold，不能报告检索准确率 |
| 3 | 材料查询 | 实时策略阻断，隔离可用 | 实时 MCP 对 MP/JARVIS/Starrydata2 均 fail-closed；隔离 `local_audit` 分别返回 MP 4 条、JARVIS 6 条、Starrydata2 1 条曲线（6 点） | `service_exposure_allowed=false`；`local_audit` 不等于生产授权 |
| 4 | 化学式分析 | 部分通过，有缺陷 | `LiFePO4` 解析、SMACT 可行性、显式电荷校验均成功；`Zz2O3` 正确报未知元素 | `LiFePO4@` 错误返回 `status=ok` 并忽略尾随 `@`，输入校验未 fail-closed |
| 5 | 晶体结构 | 受控通过 | 3 个本地 CIF（Si、NaCl、SiO2）和一个实际 POSCAR 均返回 `verified`；有限晶格、正体积、有限坐标、正占位和 PBC 检查通过 | 仅证明解析与几何检查，不证明结构模型或能量/力性质 |
| 6 | XRD 分析 | 部分通过 | Si diamond 计算得到 5 个 2θ 峰；本地匹配首选 `si-diamond`（score 0.940923、覆盖率 1.0）；图像峰位得到 4 个 x 像素 | 图像结果只有 pixel 坐标，无 2θ 标定；本地物相库只有 3 个物相，候选不等同于物相确认 |
| 7 | 图表识别 | 合成基准通过 | CV 与 VLM 都计数 4 条曲线，与合成真值一致；分类为 `line chart` | 该结论仅适用于合成样本，且 VLM 分类标签不是独立人工 Gold |
| 8 | 曲线提取 | 部分通过，校准失败 | 成功分离 4/4 条曲线；像素轨迹相对合成 GT 的 MAE 为 0.316–0.497 px，p95 最高 1.073 px | `status=degraded`，`x_axis_calibration_failed`、`pixel_coordinates_only`，`calibration_confidence=0.0`，`review_required=true` |
| 9 | 曲线分析 | 受控通过 | 高斯双峰拟合恢复中心 25.000/35.000、FWHM 1.000/2.000、面积 2.128562/1.998670；`y_at_x=2.05`，峰比 1.952381 | 为受控实坐标输入验证，不代表真实实验谱准确率 |
| 10 | 电化学分析 | 受控通过 | Randles-CPE 拟合恢复 Rs=10 Ω、Rct=100 Ω、Q=2e-5、n=0.85、R²=1.0；GCD 恒流容量计算得 1000 mAh/g | 合成受控曲线；缺少 `current_a` 或 `sample_mass_g` 时正确返回 `needs_review` / `insufficient_input` |
| 11 | 科研知识管理 | 实时只读 + 隔离写入通过 | 实时 ELN 查询 1 条、Review 查询 5 条；隔离 ELN 写入/幂等重放/审批/查询通过；隔离 Review 修订保持父文件哈希不变并生成修订和训练记录 | 生产 ELN/Review 数据库未写入；不可变修订仅做了隔离验证 |
| 12 | 批量任务 | 部分通过 | 常驻 CPU Worker 执行 `debug.echo`：`queued → claimed → completed`；`debug.transient` 第 2 次尝试恢复成功；Artifact 上传、注册、直接读取和下载均成功 | `artifact.register` Job 生成的 Artifact 未被 Job 关联：`/v1/artifacts?job_id=...` 和 Workbench 都返回 0 条；未验证服务重启后的 Job 恢复 |

## 4. 本轮发现的问题

### P1：Job → Artifact 关联缺失

验证 Job `job_e7df877b07d7466c87f1` 执行成功，注册的 Artifact 为 `eeab19e655a867b0_ebf6d2a4`，直接接口 `/v1/artifacts/{artifact_id}` 及下载均可用，下载内容与上传 JSON（90 bytes）完全一致。但是：

- `GET /v1/artifacts?job_id=job_e7df877b07d7466c87f1` 返回空列表；
- `GET /v1/jobs/job_e7df877b07d7466c87f1/workbench` 的 `artifacts.total=0`。

这会导致 Workbench 无法通过 Job 找回 Worker 产物，需优先修复并回归。

### P2：非法化学式校验不严格

`parse_composition_tool("LiFePO4@")` 返回 `status=ok`，并解析出 `LiFePO4`。输入含尾随非法字符时应 fail-closed，而不是静默丢弃非法内容。

### P3：语料外检索未拒答

查询“火星土壤超导机制 量子纠缠”时 `search_literature_tool` 仍返回 5 条不相关文献且 `status=ok`。当前只能确认 hybrid 检索可运行，不能确认拒答/OOD 校验有效。

### P4：自动坐标校准失败

合成多曲线图具备明确轴标注，但 `extract_curves` 的状态为 `degraded`，原因为 `x_axis_calibration_failed` 与 `pixel_coordinates_only`。曲线像素追踪本身通过，定量坐标空间未通过。

## 5. 证据文件与关键指纹

机器可读汇总：

- `docs/audit/wp_live_service_12_domains_20261230T035658Z/wp_live_service_12_domains_evidence.json`

本轮生成/引用的关键文件：

| 文件 | 用途 | SHA-256 |
|---|---|---|
| `data/papers/P06_Wang2017_STAM_Li-ion结构性能关系.pdf` | 文献处理真实输入 | `a9d332df1e4df1de58bb241256e40f8815628e95168db58d863980b38ecc7b5d` |
| `data/synthetic/.../synthetic_0000002_multi_curve_linear.png` | 图表与曲线提取真实输入 | `33a97f51723e052bc7b461b9edbfd15da114a2e1ae455282b7a24baba44c41c0` |
| `data/matcurvs_outputs/wp_live_20261230_synthetic_0000002_plottracer/extraction.json` | 曲线提取结果 | `b19077cc531027d972082a1a612b1c79d6d1cfe1548f8f839fc538df1749a550` |
| `data/matcurvs_outputs/wp_live_20261230_synthetic_0000002_plottracer/curve_overlay.png` | 曲线追踪叠加图 | `000572b20dffb5ea1d266e5a99eea45f82a9f9ec2f5b0ba38af8e6aafe703e0b` |
| `data/uploads/wp-live-batch-20261230/upload_102f1e0412b141a286f9176c563f1803.json` | 批量 Artifact 输入 | `eeab19e655a867b05740c1fb6fcc4aa67741c181e90dc0888b66e8d03e2d0bf4` |
| `data/artifacts/ee/eeab19e655a867b0_ebf6d2a4.json` | Artifact 元数据 | `057c330414b30c20b2f769c399b3b4eeb50347c7e7dddf53d09927f6083fa61f` |

## 6. 最终状态

- 本地服务栈：运行中，`ready=true`。
- 12 个任务域：均已执行，无跳过。
- 工程链路：多数已验证，发现 1 个高优先级 Job-Artifact 关联缺陷和 3 个部分能力缺陷。
- 科学准确性：未完成，且无任何任务域可宣称科学验证通过。
- 发布状态：`release_ready=false`。
- 本轮没有启动 WP7、创建 Release Manifest、修改模型权重、解锁 Holdout 或执行 Git 写操作。
