# WP8.1.0 Model Path 只读审计

- 审计时间：`2026-12-29T08:02:47Z`
- 范围：模型 Manifest、`config.json`、仓库 `models` 软链接、Model Registry、Model Serving、RAG 模型真实文件、MLIP 权重
- 结论：RAG 两个模型文件已经存在；当前问题是路径来源不统一，不是权重缺失。MLIP 权重存在且 SHA-256 与计划一致，但尚未登记、加载或验证推理。
- 运行状态：本轮未加载模型、未执行推理、未下载或复制权重、未修改配置或软链接。

## 1. 模型状态总览

| 资产 | 真实文件 | 文件/目录状态 | 当前可证明的能力 |
| --- | --- | --- | --- |
| Qwen3-Embedding-0.6B | `/root/autodl-tmp/local-llama/models/Qwen3-Embedding-0.6B` | 存在；`model.safetensors` 1,191,586,416 字节 | 权重和服务文件存在；历史语义索引存在；本轮未加载推理 |
| BGE Reranker v2-m3 | `/root/autodl-tmp/local-llama/models/BAAI-bge-reranker-v2-m3` | 存在；`model.safetensors` 2,271,071,852 字节 | 权重和服务文件存在；本轮未加载推理 |
| MACE-MP-0b3 Medium | `/root/for_SICCAS/local-llama/models/mlip/mace-mp-0b3-medium.model`（经项目 `models/mlip` 访问） | 存在；79,472,952 字节 | 文件存在且 SHA-256 匹配；未注册、未加载、未推理 |
| 语义索引 | `data/semantic_index_qwen3_0.6b/` | `metadata.json` 与 `embeddings.npy` 存在 | 14,872 条、维度 1024、cosine；metadata 记录的模型路径为 Qwen3 实际目录 |

## 2. RAG 模型

### 2.1 Qwen3-Embedding-0.6B

实际目录：

```text
/root/autodl-tmp/local-llama/models/Qwen3-Embedding-0.6B
```

关键文件：

```text
config.json                    727 bytes
model.safetensors      1,191,586,416 bytes
tokenizer_config.json        9,706 bytes
```

当前配置：

```text
config.json → retrieval.embedding_model = /root/autodl-tmp/local-llama/models/Qwen3-Embedding-0.6B
config.json → retrieval.use_dense = true
config.json → retrieval.semantic_index_dir = data/semantic_index_qwen3_0.6b
```

索引元数据：

```text
count = 14872
dimension = 1024
metric = cosine
model = /root/autodl-tmp/local-llama/models/Qwen3-Embedding-0.6B
```

当前判断：

```text
model_file_present = true
config_path_resolved = true
semantic_index_present = true
manifest_project_path_resolved = false
live_inference_verified_this_round = false
```

### 2.2 BGE Reranker v2-m3

实际目录：

```text
/root/autodl-tmp/local-llama/models/BAAI-bge-reranker-v2-m3
```

关键文件：

```text
config.json                    795 bytes
model.safetensors      2,271,071,852 bytes
tokenizer_config.json        1,173 bytes
tokenizer.json          17,098,273 bytes
```

当前配置：

```text
config.json → retrieval.reranker_model = /root/autodl-tmp/local-llama/models/BAAI-bge-reranker-v2-m3
config.json → retrieval.use_reranker = true
```

当前判断：

```text
model_file_present = true
config_path_resolved = true
manifest_project_path_resolved = false
live_inference_verified_this_round = false
```

### 2.3 RAG 路径冲突

三个路径来源当前不一致：

| 来源 | 记录方式 | 解析结果 |
| --- | --- | --- |
| `config.json` | 两个模型均使用绝对路径 | 指向 `/root/autodl-tmp/local-llama/models/...`，文件存在 |
| `deploy/model_assets.manifest.json` | `models/Qwen3-Embedding-0.6B`、`models/BAAI-bge-reranker-v2-m3` | 相对仓库根目录查找 |
| 仓库 `models` 软链接 | 指向 `/root/for_SICCAS/local-llama/models` | 该目录没有这两个 RAG 模型 |

因此执行项目默认路径检查会得到：

```text
verify_model_assets.py --profile rag
→ exit 2
→ missing = 2
```

传入实际模型根目录后：

```text
verify_model_assets.py \
  --profile rag \
  --external-models-dir /root/autodl-tmp/local-llama/models
→ exit 0
→ ok = 2
```

这说明检查失败是路径命名空间不一致造成的，不是模型文件不存在。

## 3. MLIP：MACE-MP-0b3 Medium

项目内可见路径：

```text
models/mlip/mace-mp-0b3-medium.model
```

实际解析路径：

```text
/root/for_SICCAS/local-llama/models/mlip/mace-mp-0b3-medium.model
```

文件信息：

```text
size   = 79,472,952 bytes
sha256 = 2f2be696351ac9e94fbe01cdfb6f017679acdbd2db7645209ef55fec9826b012
```

该 SHA-256 与计划文档记录的哈希一致。计划中出现的 `.mode` 是笔误，实际文件后缀为 `.model`。本轮没有重新核验该哈希的上游可信来源，因此只能证明“本地文件与计划记录一致”，不能独立证明上游来源链已经闭合。

当前接入状态：

| 检查项 | 当前结果 |
| --- | --- |
| 权重文件存在 | `true` |
| 本地 SHA-256 与计划一致 | `true` |
| 上游可信哈希证据复核 | `pending`（本轮只读，未联网复核） |
| 登记到 `deploy/model_assets.manifest.json` | `false` |
| 登记到 `ModelRegistry` | `false` |
| `MLIPService` 文件发现 | `true`，状态为 `contract_verified` |
| 显式加载模型 | `false`，本轮未执行 |
| Energy / Forces / Stress 推理 | `false`，本轮未执行 |
| 物理一致性验证 | `false`，本轮未执行 |
| 生产启用 | `false` |

`model_services/mlip.py` 的 `availability()` 当前因为检测到文件而返回 `contract_verified`。该状态只表示候选文件存在并暴露了服务契约，不代表模型可运行或预测结果可信。Agent CUDA 环境当前没有 `mace-torch` 发行包；实际加载所需的 MACE/PyTorch/ASE 兼容性仍需在 WP8.4 单独验证。

## 4. Manifest、Registry 与 Serving 的分工

### 4.1 Manifest

`deploy/model_assets.manifest.json` 当前包含 13 个资产。项目路径检查的结果是 11 个可解析、2 个缺失；缺失项均为 RAG 模型。MLIP 不在 Manifest 中。

Manifest 覆盖的主要资产类别：

- Chat 与视觉模型；
- RAG embedding 与 reranker；
- MatCurvs axis、legend、foreground、instance router；
- 两个项目 JSON 模型；
- BandGap Random Forest 权重与元数据。

### 4.2 Model Registry

`matcurvs_patch/runtime/model_registry.py` 支持：

- 从 Manifest 读取资产；
- 校验路径、大小和单文件 SHA-256；
- 通过 `external_models_dir` 覆盖 `models/` 前缀的解析根。

但是当前默认 `ModelRegistry.from_manifest()` 不自动读取 `config.json` 中的绝对模型路径。RAG 模型只有在显式传入 `external_models_dir` 时才能被 Registry 解析。当前生产调用链也没有把 Literature MCP 的模型加载接到 `ModelServingRuntime`。

### 4.3 实际 Serving

实际文献检索入口 `mcp_servers/literature.py` 直接读取 `config.json`：

- 通过 `retrieval.embedding_model` 和 `retrieval.reranker_model` 构造本地模型路径；
- 路径不存在时显式标记 `embedding_model_missing` 或 `reranker_model_missing`，并降级到 BM25；
- 直接使用 Transformers 后端加载，不经过 `ModelRegistry` 的统一资产身份解析。

因此当前存在两套并行的模型身份解析：

```text
Manifest / ModelRegistry / verify_model_assets.py
    → 项目 models/ + 可选 external_models_dir
config.json / Literature MCP
    → 绝对路径
```

两者在 RAG 模型上指向不同位置，造成“文件存在但默认检查报 missing”的状态。

### 4.4 MLIP Service

`MLIPService` 当前只按仓库根目录下的 `models/mlip` 查找文件。由于 `models` 软链接指向 `/root/for_SICCAS/local-llama/models`，该服务可以发现当前 MLIP 权重；但它没有使用 Manifest 或 Registry，也没有提供真实加载适配器。

## 5. 其他 Manifest 资产

除两个 RAG 模型外，其余 11 个 Manifest 资产均可从项目路径解析，包含：

- Chat 模型 `Qwen3-14B-Q4_K_M.gguf`；
- 两个视觉模型目录；
- MatCurvs 的 axis 和 legend 权重；
- 项目 foreground 与 instance router checkpoint；
- 两个 JSON 评分模型；
- BandGap 随机森林模型与元数据。

这些资产的存在性检查通过，但本轮没有重新加载或推理任何一个模型。模型文件存在不等于运行时可用、推理正确或科学准确。

## 6. 原因归类

| 问题 | 归类 | 影响 |
| --- | --- | --- |
| RAG 实际模型在 `/root/autodl-tmp/local-llama/models`，仓库 `models` 指向 `/root/for_SICCAS/local-llama/models` | 路径与资产身份不一致 | Manifest 检查误报缺失；不同入口可能采用不同解析结果 |
| `config.json` 使用绝对路径，Manifest 使用项目相对路径 | 配置与发布资产治理不一致 | 无法由单一资产根目录统一验证 |
| `ModelRegistry` 与 `ModelServingRuntime` 未接入现网 Literature 检索入口 | 架构/接线不一致 | 运行时没有统一资产校验和加载追踪 |
| MLIP 未进入 Manifest/Registry | 资产治理缺失 | `MLIPService` 只能做文件发现，无法形成可追溯的模型版本与许可闭环 |
| MLIP 缺少 `mace-torch` | 运行时依赖缺口 | 即使文件存在也不能据此报告模型可加载 |
| RAG 模型 `sha256` 在 Manifest 中为空 | 完整性治理缺口 | 只能验证路径存在，不能验证权重完整性 |

## 7. WP8.2.1 路径统一建议

本阶段不修改路径。后续获得相应审批后，建议按以下顺序处理：

1. 先确定唯一资产引用原则：模型资产以显式 `model_root` / `model_roots` + 相对资产标识引用，不再由各调用方分别维护绝对路径和软链接。
2. 在同一个解析入口同时服务于 `verify_model_assets.py`、`ModelRegistry` 和 Literature MCP；避免完成检查后又由另一套代码重新拼路径。
3. 允许按资产或 profile 配置模型根目录，不要求把两个已有模型根目录中的数 GB 权重复制到仓库内。
4. 为 RAG 资产补充文件大小和 SHA-256；先把权重指纹纳入 Manifest，再讨论生产加载。
5. 在 WP8.4 单独为 MLIP 增加 Manifest 登记、来源/许可证据、运行时兼容性、固定结构推理和物理一致性测试；不要因为文件存在就标记可生产使用。
6. 以上变更属于配置/Manifest/解析代码治理，需在 G3 后单独批准和回滚验证，不在 WP8.1.0 中执行。

## 8. 验证记录

- `verify_model_assets.py --profile all --allow-missing --json`：`ok=false`，11 个资产可解析，2 个 RAG 资产按默认项目路径解析不到。
- `verify_model_assets.py --profile rag --external-models-dir /root/autodl-tmp/local-llama/models --json`：`ok=true`，2 个 RAG 资产可解析。
- MLIP 文件：存在，79,472,952 字节，SHA-256 与计划记录一致。
- `MLIPService.availability()`：返回 `contract_verified`，只代表候选文件被发现，不代表加载或推理通过。
- 本轮未改变软链接、模型文件、Manifest、Registry、`config.json`、环境或数据库。

## 9. 阶段结论

WP8.1.0 的模型路径审计完成：

- RAG 两个模型的真实文件位置已确认；
- Manifest、配置和 `models` 软链接之间的冲突已确认；
- MLIP 权重的实际路径和 SHA-256 已确认；
- 已明确区分“文件存在”“契约检查”“模型加载”“推理验证”和“生产启用”。

结论停在 G1，等待人工确认 WP8.1.1 范围及是否另行授权路径治理或受控运行环境恢复。
