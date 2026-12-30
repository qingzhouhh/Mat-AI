# Stage 20 WP6.5：发布资产治理与候选完整性审计（只读）

- 审计时间：`2026-12-29T00:27:54+00:00`
- 状态：`blocked`；`release_ready=false`；`formal_release_manifest_created=false`。
- 审计模式：只读盘点、指纹核对、许可与证据绑定；未创建环境、安装依赖、下载资产、训练、执行 Holdout 或启动/修改服务。
- 统一资产：`108` 项；模型资产：`18` 项；可发布资产：`0` 项。
- 许可对象：`29` 项；已批准发布许可：`0` 项；完整第三方声明包：`false`。
- 发布阻断：`18` 项，其中正式发布阻断 `16` 项；6 类强制保留问题均保留。

## 1. 当前结论

本轮完成了发布资产的统一盘点和可追溯绑定，但没有形成可发布候选。资产存在、文件指纹匹配、接口契约通过或历史推理成功，都不能替代许可批准、固定环境闭包、独立 Holdout、正式 Release Manifest 或真实回滚验证。

| 项目 | 当前结果 |
| --- | --- |
| 统一资产 | 108 项，fingerprint 已验证 104，缺失 4 |
| 模型对象 | 18 项：存在 14，缺失 4 |
| 模型路径 | 外部符号链接 7，回退路径 2，项目直连 2 |
| 许可与权限 | 29 个对象；批准发布许可 0；全部模型与数据保持 fail-closed |
| 发布 profile | 5 个：准入 0，阻断 3，排除 2 |
| 历史证据 | Git 工作区干净：false；环境闭包：partially_verified |

## 2. 模型与运行资产绑定

模型资产共 18 项。每个模型都记录了内容摘要或目录树摘要、解析路径、Manifest 登记状态、运行时入口、关联运行组件和阻断原因。

| 模型资产 | 存在 | 指纹 | Manifest | 绑定额度 | 主要阻断 |
| --- | :---: | --- | :---: | --- | --- |
| `model:band-gap-rf-metadata` | 是 | `fe6f824454d8…` | 是 | blocked | unapproved_external_symlink、license_evidence_not_approved |
| `model:band-gap-rf-model` | 是 | `f00bc69ca7f2…` | 是 | blocked | unapproved_external_symlink、license_evidence_not_approved |
| `model:chat-qwen3-14b-q4-k-m` | 是 | `500a8806e85e…` | 是 | blocked | unapproved_external_symlink、license_evidence_not_approved |
| `model:curve-connection-scorer-v1` | 是 | `10b466793fab…` | 是 | blocked | license_evidence_not_approved |
| `model:evidence-fusion-ranker-v3` | 是 | `d0e8a70483e4…` | 是 | blocked | license_evidence_not_approved |
| `model:matcurvs-axis-yolo` | 是 | `cfec499d888f…` | 是 | blocked | unapproved_external_symlink、license_evidence_not_approved |
| `model:matcurvs-legend-yolo` | 是 | `9e1bbdfcabef…` | 是 | blocked | unapproved_external_symlink、license_evidence_not_approved |
| `model:official-matcurvs-foreground` | 否 | — | 否 | missing | asset_not_bundled |
| `model:official-matcurvs-subfigure` | 否 | — | 否 | missing | asset_not_bundled |
| `model:paddleocr-pp-lcnet-x1-0-textline-ori` | 是 | `0de2bcf996cf…` | 否 | blocked | runtime_cache_not_registered_in_manifest、license_evidence_not_approved |
| `model:paddleocr-pp-ocrv5-server-det` | 是 | `183146fe9d99…` | 否 | blocked | runtime_cache_not_registered_in_manifest、license_evidence_not_approved |
| `model:paddleocr-pp-ocrv5-server-rec` | 是 | `63853f062a5f…` | 否 | blocked | runtime_cache_not_registered_in_manifest、license_evidence_not_approved |
| `model:project-foreground-hybrid` | 是 | `747ce0d45602…` | 是 | blocked | fallback_path_used、license_evidence_not_approved |
| `model:project-instance-router` | 是 | `0bef8266b1f4…` | 是 | blocked | fallback_path_used、license_evidence_not_approved |
| `model:rag-bge-reranker-v2-m3` | 否 | — | 是 | missing | asset_missing |
| `model:rag-qwen3-embedding-0-6b` | 否 | — | 是 | missing | asset_missing |
| `model:vision-qwen2-5-vl-7b` | 是 | `e4849f88043a…` | 是 | blocked | unapproved_external_symlink、approved_directory_digest_missing、license_evidence_not_approved |
| `model:vision-qwen3-vl-4b` | 是 | `0af633891c04…` | 是 | blocked | unapproved_external_symlink、approved_directory_digest_missing、license_evidence_not_approved |

外部符号链接的目标路径已逐项写入机器可读绑定报告；配置文件存在不等于模型已验证可加载。本轮没有启动生产服务或新增模型推理。

## 3. 许可证与使用权限

| 类别 | 对象数 | 当前决定 |
| --- | ---: | --- |
| 模型资产 | 18 | 0 个批准；保留路径、许可、训练谱系或缺失状态 |
| 运行组件 | 受 WP6.4.5 指纹约束 | 源码许可证不等于权重或模型许可；第三方声明包未完成 |
| 外部数据源 | Materials Project、JARVIS、Starrydata2 | 仅允许隔离本地审计；生产与外部暴露均阻断 |
| 项目治理数据 | MatCurvs L1 stage4-v1 | 访问受控、不可公开发布；Holdout 保持锁定 |

访问级别未上调，始终保留 `local_only`、`internal_research`、`internal_production`、`external_exposure` 四级的 fail-closed 边界。`service_exposure_allowed=true` 没有被当作授权证据。

数据源状态：

| 数据源 | 最高批准级别 | 许可状态 | 生产访问 |
| --- | --- | --- | --- |
| Materials Project | `local_only` | 许可待审 | 阻断 |
| JARVIS-DFT 3D | `local_only` | CC BY 4.0 已识别，项目生产批准未记录 | 阻断 |
| Starrydata2 | `local_only` | 数据/曲线许可已识别，论文原图与独立标注未覆盖，项目批准未记录 | 阻断 |

## 4. 历史证据与验收边界

| 维度 | 状态 | 说明 |
| --- | --- | --- |
| 代码测试 | `partially_verified` | WP6 收口记录的历史测试通过，但未绑定当前未提交工作区 |
| 接口契约 | `partially_verified` | Stage 7 记录 41/41 工具契约通过，但未绑定当前工作区 |
| 模型真实推理 | `partially_verified` | Stage 8 记录 11 个模型加载和推理结果；历史报告未对全部目录权重重算 SHA-256，也未绑定当前环境锁 |
| 数据科学有效性 | `partially_verified` | 存在 Stage 10 指标记录，但缺少独立、已授权的人工真值 Holdout |
| 许可证授权 | `blocked` | 模型、权重、第三方声明与数据生产使用授权均未批准 |
| 发布门禁 | `blocked` | WP6.4.5 状态为 partially_verified，Stage 8 三个门禁仍开放，正式 Release Manifest 不存在 |

Git、锁文件、环境快照、模型与数据摘要、历史测试命令和 Trace ID 均写入历史证据绑定 JSON。历史测试通过只说明当时记录的结果，不等于当前未提交工作区已经完成正式发布验收。

## 5. 强制保留的发布阻断

| 强制项 | 当前状态 | 是否保留 |
| --- | --- | :---: |
| Agent CUDA 环境的 sse-starlette 版本与锁文件不一致 | `blocked` | 是 |
| 干净环境重建尚未验证 | `blocked` | 是 |
| GPU 完整性尚未复验 | `blocked` | 是 |
| 没有独立且已授权的人工真值 Holdout | `missing` | 是 |
| 缺少正式发布 Manifest | `blocked` | 是 |
| 缺少经过验证的真实回滚 | `blocked` | 是 |
| Materials Project、JARVIS 与 Starrydata2 的生产使用授权尚未完成 | `requires_authorization` | 是 |

完整阻断责任矩阵见 `wp6_5_release_blocker_matrix.json`。本轮未修改 WP6.4.5 验收报告，`clean_rebuild_verified=false`、`wp6_4_complete=false`、`release_ready=false` 保持不变。

## 6. Profile 准入

| Profile | 决定 | 失败门禁 |
| --- | --- | --- |
| `chat` | `blocked` | attribution_notice_ready、license_evidence_approved、path_contract_satisfied |
| `full_demo` | `blocked` | approved_digest_verified、attribution_notice_ready、license_evidence_approved、path_contract_satisfied |
| `project_models` | `blocked` | attribution_notice_ready、license_evidence_approved、path_contract_satisfied |
| `rag` | `excluded_unavailable` | approved_digest_verified、asset_present、attribution_notice_ready、license_evidence_approved、path_contract_satisfied |
| `official_matcurvs_reproduction` | `excluded_out_of_scope` | approved_digest_verified、asset_present、attribution_notice_ready、license_evidence_approved、manifest_registered、path_contract_satisfied |

`rag` 因两个可选模型缺失而被明确排除为不可用；`official_matcurvs_reproduction` 因官方权重未提供且无授权而排除在当前声明之外。其余 profile 均阻断，未产生任何已准入声明。

## 7. 输出制品

| 文件 | SHA-256 |
| --- | --- |
| `docs/release/stage20/wp6_model_dependencies/wp6_5_acceptance.json` | `c1143445a98ee6e31182a9d6ad42d8d6ae81046a94007928d7f94c60ff2e856b` |
| `docs/release/stage20/wp6_model_dependencies/wp6_5_release_blocker_matrix.json` | `e25dc569c54fd095590be3df8957b11cee9966b3dc492497b6409dcfc7fe506f` |
| `docs/release/stage20/wp6_model_dependencies/wp6_5_release_candidate_binding.json` | `1e09be0c3ea8516cfecfe1d6da2c11d841276a29908aae9a4738b4e89f28eabf` |
| `docs/release/stage20/wp6_model_dependencies/wp6_5_historical_evidence_binding.json` | `927b8edaf9813a5abc12de9f7810f76b1735bba9895865f0094ddfc062b373f3` |
| `docs/release/stage20/wp6_model_dependencies/wp6_5_license_permission_matrix.json` | `15f49f5061be273898f052350526d82296885135bba8408adaceff4f334d5ca0` |
| `docs/release/stage20/wp6_model_dependencies/wp6_5_model_runtime_binding.json` | `48497ac2967c5d46e6763bd8b0afc828bf5c715bc6050cfdb6cd68fcb7a96484` |
| `docs/release/stage20/wp6_model_dependencies/wp6_5_profile_admission_delta.json` | `eaf82e9e9a7c5cf52ae19f13f9808ea3ae4175e9da175cf9af89075f85915635` |
| `docs/release/stage20/wp6_model_dependencies/wp6_5_release_candidate_audit.json` | `ce97889612bc386e799565b79057e9cc658058d18aaa2d6dda9f29554565e21b` |
| `docs/release/stage20/wp6_model_dependencies/wp6_5_unified_asset_inventory.json` | `a0f24a58b2097368cc8394075fcdadd90ce1ff7b37b61f02ad248bb6099cd20b` |

## 8. 下一步

1. 在受控环境修复 `sse-starlette` 差异并完成干净重建。
2. 固定模型、项目模型、PaddleOCR 缓存与第三方运行组件的唯一发布路径和批准摘要。
3. 完成许可证、训练谱系、NOTICE 与数据生产授权审查。
4. 在单独授权下完成 GPU 完整性复验、独立 Holdout 验证和真实回滚。
5. 上述门禁关闭后，再由 WP7 决定是否创建正式 Release Manifest。

本轮到此暂停，不进入 WP7。
