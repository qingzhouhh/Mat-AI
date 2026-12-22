# 开源在线文献检索接入说明

更新日期：2026-12-15

## 1. 定位

原有 `search_literature` 检索的是本地静态材料文献库，优点是快、可离线、可重复；
缺点是**不能证明结果是最新的**。为了补知识新鲜度，本轮新增独立工具：

```text
search_online_literature
```

它和本地检索是两条明确区分的路径：

```text
本地 RAG: search_literature
  -> 本地 BM25 + Qwen3-Embedding + RRF + BGE reranker（显存不足时显式降级 BM25）

在线开放源: search_online_literature
  -> OpenAlex / Crossref / arXiv / Europe PMC
  -> 默认不调用；只有用户明确需要最新/在线文献或 planner 选择该工具时才联网
```

在线结果永远标记 `corpus_mode=online_open_sources` 和 `freshness_verified=true`，
不会冒充本地知识库；只有至少一个 provider 真正请求成功时，才把
`freshness_verified` 设为 `true`。

## 2. 为什么选择这四个源

| Provider | 类型 | 适合的材料问题 | API key |
| --- | --- | --- | --- |
| OpenAlex | 开放学术图谱 | 论文、作者、年份、OA 状态、引用信息 | 不需要 |
| Crossref | DOI/出版元数据 | 精确 DOI、期刊、卷期、许可证 | 不需要 |
| arXiv | 预印本 | 最新方法、计算/机器学习/材料预印本 | 不需要 |
| Europe PMC | 生命科学与交叉学科 | 电池/材料与生物界面、开放全文元数据 | 不需要 |

这四个接口都允许公开访问，不需要购买 API。它们提供的是**元数据和摘要**，
不是盗版全文；需要全文时仍应遵循出版方/OA 许可证。

如果未来要接 Semantic Scholar、PubMed、DataCite、Unpaywall 等，也可沿用同一
provider 接口模式；当前不为了“多而全”一次性接入不稳定源。

## 3. 调用方式

Tool Lab / REST 示例：

```bash
curl -sS http://127.0.0.1:8090/v1/tools/run \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: local-user' \
  -d '{
    "tool_name": "search_online_literature",
    "arguments": {
      "query": "LiCoO2 high voltage cathode 2024",
      "top_k": 5,
      "providers": "openalex,crossref,arxiv,europe_pmc",
      "since_year": 2022,
      "timeout_seconds": 8
    }
  }' | /root/autodl-tmp/local-llama/venv/bin/python -m json.tool
```

输入约束：

```text
query             必填，空串返回 error:query_required
top_k             1..20，默认 5
providers         逗号分隔；默认四个全部启用
since_year        可选年份过滤
timeout_seconds   2..15 秒，默认 8 秒
```

可选环境变量：

```bash
export MATERIAL_AGENT_ONLINE_CONTACT='you@example.org'
```

OpenAlex 和 Crossref 会把这个联系方式放入 `mailto`，同时进入 User-Agent，
用于礼貌池/限流识别。没有填也能工作，但生产环境建议填一个管理员邮箱。

## 4. 结果结构

```json
{
  "status": "ok|degraded|error",
  "query": "...",
  "results": [
    {
      "source": "openalex",
      "source_id": "W...",
      "title": "...",
      "doi": "10.xxxx/xxxx",
      "url": "https://...",
      "year": 2025,
      "published_at": "2025-...",
      "authors": ["..."],
      "abstract": "...",
      "license": "gold|cc-by|...",
      "fetched_at": "2026-12-15T...Z",
      "corpus_mode": "online_open_sources",
      "freshness_verified": true,
      "also_found_in": ["crossref"]
    }
  ],
  "providers": {
    "openalex": {"status": "ok", "error": null, "count": 5, "latency_ms": 420.1},
    "crossref": {"status": "error", "error": "TimeoutError: ...", "count": 0, "latency_ms": 8001.2}
  },
  "meta": {
    "corpus_mode": "online_open_sources",
    "freshness_verified": true,
    "retrieved_at": "...",
    "requested_providers": ["openalex", "crossref", "arxiv", "europe_pmc"],
    "successful_providers": 3,
    "failed_providers": 1,
    "since_year": 2022,
    "timeout_seconds": 8.0,
    "local_knowledge_used": false
  }
}
```

## 5. 降级与失败策略

在线检索按“单 provider 隔离”实现：

- 四个 provider 并发请求，每个 provider 独立超时；
- 单 provider 失败不影响其他 provider；
- 每个 provider 间隔至少 0.2 秒，降低触发限流的概率；
- 单响应最大 4 MB，防止异常大包拖垮服务；
- 结果按 DOI 优先、否则按归一化标题去重；
- 合并采用 round-robin（各 provider 轮流取第 1、第 2 名），避免 OpenAlex
  的排序完全淹没 arXiv/Crossref；
- 重复命中会记录到 `also_found_in`，不是重复展示多条；
- 部分成功：`status=degraded`，仍返回可用结果并暴露失败 provider；
- 全部失败：`status=error`、`error=all_online_providers_failed`，不会伪装成
  “检索到了但没结果”；
- 在线调用不会自动写本地 RAG 索引，避免未经审核的外部内容污染本地知识库。

## 6. 与本地 RAG 如何配合

推荐回答策略：

1. 先查本地 `search_literature`，得到可审计的本地片段；
2. 若用户明确问“最新/近期/在线文献”，再调用 `search_online_literature`；
3. 回答中标注来源是 `local_snapshot` 还是 `online_open_sources`；
4. 在线只给元数据/摘要时，不编造未返回的正文结论；
5. 如果在线源全部失败，明确说“本次在线检索失败”，不要改用本地旧结果却声称
   是最新结果。

## 7. 当前限制与行业规范

- 在线源返回的是论文元数据和摘要，不能替代全文精读或系统综述；
- 不同 provider 的摘要完整度不同，部分论文只有标题/DOI；
- 没有引用网络扩展和全文向量化；要做系统综述需要全文许可、去重、筛选、
  偏倚和 PRISMA 流程；
- 不要把在线检索结果直接写进默认训练集；进入训练前应保存快照、许可证、
  抓取时间和人工筛选状态；
- A/B 评测里应单独计算“本地 RAG”和“在线 RAG”的结果，不能混成一个指标。

## 8. 本地测试

```bash
/root/autodl-tmp/local-llama/venv/bin/python -m pytest -q \
  agent/tests/test_p0_p1_p2_materials_extensions.py \
  -k online_literature
```

测试覆盖：四源并发部分失败、DOI 去重、`also_found_in`、`degraded` 状态、
全部 provider 失败时的显式 `error`。

2026-12-15 本地联网复核（`LiCoO2 cathode`，`top_k=3`，`timeout=8s`）：
OpenAlex、Crossref、arXiv 均返回正常结果，Europe PMC 本次读取超时；最终工具
返回 `status=degraded` 和 3 条去重结果，没有因为单源失败而整体报错。这也验证
了“部分成功可用、失败源显式暴露”的降级策略。随后通过真实 HTTP MCP 边界以
6 秒超时复测，四源均返回 `ok`，工具返回 `status=ok`、2 条去重结果和
`freshness_verified=true`，说明正常路径和部分失败路径都已验证。
