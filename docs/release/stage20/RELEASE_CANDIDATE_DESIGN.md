# Stage 20 WP2：Release Candidate 资产绑定

生成时间：`2026-12-28T08:34:28+00:00`。本清单是 `release_candidate`，不是正式 Release Manifest；`release_ready=false`。

## 目标与边界

本阶段把源码、模型、数据、运行依赖、服务、验证证据和回滚要求绑定到同一份候选清单，用于人工审查和后续门禁复验。清单允许明确记录缺失资产、待审核授权和未绑定证据，不会把这些状态改写为发布通过。

| 项目 | Release Candidate | 正式 Release Manifest |
| --- | --- | --- |
| 用途 | 汇总待审核资产和阻断项 | 作为正式发布版本使用 |
| `official` | `false` | `true` |
| `release_manifest` | `false` | `true` |
| 缺失资产 | 必须显式记录 | 不允许 |
| 待审核授权 | 可以记录 | 不允许 |
| 证据版本 | 可标记未绑定 | 必须绑定当前候选 |
| 当前状态 | WP2 生成 | 尚未创建 |

## 交付物

| 文件 | 作用 |
| --- | --- |
| `docs/release/stage20/RELEASE_CANDIDATE_DESIGN.md` | 设计、运行方式和发布转换条件 |
| `docs/release/stage20/RELEASE_CANDIDATE_ASSET_SCHEMA.json` | 候选清单字段和校验约束 |
| `docs/release/stage20/release_candidate_inventory.json` | 当前工作区候选资产清单 |

## 资产记录约定

每项资产至少包含以下字段，字段定义与正式 Release Manifest 保持可映射关系：

| 字段 | 含义 |
| --- | --- |
| `asset_id` | 资产在候选清单中的稳定标识 |
| `asset_type` | 源码、模型、数据、依赖、运行时、服务、验证证据或回滚引用 |
| `version` | Git Commit、上游 revision、数据集版本或内容摘要 |
| `source` | 上游仓库、数据来源或仓库路径 |
| `path` / `external_reference` | 项目相对路径或外部引用；缺失资产可以为空 |
| `sha256` | 实际计算的 SHA-256；目录或不重算大文件时为空 |
| `size` | 实际字节数；未知时为 `null` |
| `verification_status` | `verified`、`missing`、`declared_digest_unverified` 等 |
| `authorization_status` | 发布授权、仓库许可、仅本地审计或待审核 |
| `evidence_reference` | 对应 Manifest、报告、配置或控制文件 |
| `release_eligible` | 只有完整性和授权同时满足时为 `true` |

缺失资产不会使用虚构路径或摘要，统一记录为：

```json
{"verification_status": "missing", "release_eligible": false}
```

## 当前候选状态

- 候选 ID：`rc-20261228T083429Z-f2dc0b77d924`
- Git HEAD：`f2dc0b77d924e49d132d635d701bba7d9723b3c2`；分支：`main`；工作树干净：`false`
- 资产总数：60；可直接进入发布的资产数：0
- 缺失资产：3；其中必需资产缺失：1
- 12 项门禁中已绑定当前候选并可达标：0
- 候选摘要：`3d75c9b14d55b8c248623648965b6094f6c8640cf93c7ebbe4cc76a92224aa14`

当前阻断项：

- `candidate_working_tree_dirty`
- `required_asset_missing`
- `required_asset_digest_not_verified`
- `model_authorization_pending_review`
- `dependency_authorization_not_assessed`
- `material_data_not_authorized_for_release`
- `service_runtime_binding_not_probed`
- `release_gates_not_candidate_bound`
- `formal_release_manifest_missing`
- `actual_rollback_not_verified`

## 组件范围

| 组件 | 清单内容 | 说明 |
| --- | --- | --- |
| Source Code | Git Commit、工作树状态、源码与配置逐文件 SHA-256 | 脏工作树不会被当作正式发布版本 |
| Model Assets | 13 项模型 Manifest、实际路径、版本、大小和可达摘要 | 目录型权重未做全量哈希时保持未验证 |
| Data Assets | MP、JARVIS、Starrydata2、MatCurvs 数据 Manifest 与控制文件 | 外部数据保持仅本地审计状态 |
| Runtime | Python、GPU 只读观测、依赖文件和公开配置样例 | 不读取本地密钥配置 |
| Services | 7 个 MCP Server（44 个工具）、Agent API、模型服务绑定 | WP2 不探测运行中服务 |
| Verification | Stage 8、14–19 和 Stage 20 WP0/WP1 证据 | 历史证据不自动绑定当前候选 |
| Rollback | 上一稳定版本、恢复步骤和真实回滚状态 | 当前没有正式上一版本，真实回滚未验证 |

## 发布门禁证据绑定

| 门禁 | 来源状态 | 证据存在 | 候选状态 |
| --- | --- | --- | --- |
| 代码检查 (`code_checks`) | `needs_review` | `true` | `needs_candidate_rebind` |
| 单元测试 (`unit_tests`) | `needs_review` | `true` | `needs_candidate_rebind` |
| MCP 契约测试 (`mcp_contract_tests`) | `needs_review` | `true` | `needs_candidate_rebind` |
| Agent E2E 测试 (`agent_e2e_tests`) | `local_verified_unbound` | `true` | `needs_candidate_rebind` |
| 模型加载测试 (`model_loading`) | `partial_local_evidence` | `true` | `needs_candidate_rebind` |
| 模型真实推理测试 (`real_model_inference`) | `local_verified_unbound` | `true` | `needs_candidate_rebind` |
| 数据来源与权限检查 (`data_source_and_permissions`) | `blocked_for_release` | `true` | `needs_candidate_rebind` |
| Trace 检查 (`trace`) | `local_verified_unbound` | `true` | `needs_candidate_rebind` |
| 故障注入测试 (`fault_injection`) | `local_verified_unbound` | `true` | `needs_candidate_rebind` |
| 安全扫描 (`security_scan`) | `scanned_current_worktree_unbound` | `true` | `needs_candidate_rebind` |
| Release Manifest 检查 (`release_manifest`) | `blocked` | `false` | `needs_candidate_rebind` |
| 回滚验证 (`rollback_verification`) | `blocked` | `true` | `needs_candidate_rebind` |

## 运行与校验

生成 WP2 候选清单：

```bash
PY="${MATERIAL_AGENT_PYTHON:-.venv/bin/python}"
"$PY" scripts/run_stage20_wp2_audit.py --overwrite --json
```

需要同时重算大型模型文件内容摘要时增加 `--hash-large-files`。默认会计算小文件摘要，对大型模型权重记录声明摘要和实际大小，并保持未验证状态，避免批量读取数十 GB 权重。

候选清单包含 `candidate_digest`，用于检测字段被改动：

```bash
"$PY" - <<'PY'
import json
from pathlib import Path
from matcurvs_patch.runtime.stage20_release_candidate import validate_release_candidate_inventory
path = Path('docs/release/stage20/release_candidate_inventory.json')
check = validate_release_candidate_inventory(json.loads(path.read_text()), root='.', verify_files=True)
print(json.dumps(check, ensure_ascii=False, indent=2))
PY
```

## 转为正式发布的条件

1. 源码改动按 Stage 边界审查并提交，工作树干净。
2. 关键模型实际摘要、许可和运行配置完成人工确认。
3. 外部材料数据的生产访问、训练和再分发边界完成授权审查。
4. 12 项门禁形成与候选 Commit 和资产摘要一致的通过证据。
5. 在目标环境完成真实版本回滚与恢复检查。
6. 完成 WP7 最终评估并取得明确人工发布授权后，才创建正式 `data/release_manifest.json`。

## 兼容关系

候选 Schema 保留正式 Release Manifest 的核心概念：Git Commit、配置、模型、数据 Manifest、环境依赖、评估报告、已知问题和回滚目标。WP2 不创建正式 Manifest，也不修改现有业务、生产模型、服务、配置、数据库或 MatCurvs Train/Validation/Holdout。
