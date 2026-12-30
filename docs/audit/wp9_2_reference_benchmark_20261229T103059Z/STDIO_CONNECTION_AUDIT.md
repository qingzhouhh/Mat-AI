# STDIO MCP 连接审计

状态：`verified`。本次审计为每个 Server 启动独立的一次性子进程，不接触已有长期运行的 STDIO MCP 进程。

| Server | 状态 | 期望工具 | 实际工具 | 最小调用 | 耗时(s) |
| --- | --- | --- | --- | --- | --- |
| materials-literature | verified | 2 | 2 | search_literature_tool | 10.9379 |
| materials-property | verified | 6 | 6 | predict_property_tool | 2.6894 |
| materials-structure | verified | 3 | 3 | parse_composition_tool | 1.2231 |
| materials-calc | verified | 13 | 13 | validate_units | 1.6077 |
| materials-document | verified | 10 | 10 | search_pdf_document | 1.6721 |
| matcurvs | verified | 6 | 6 | count_chart_curves_cv | 7.7369 |
| materials-eln | verified | 4 | 4 | search_experiments | 1.2884 |

## 负面测试

- 不存在的 Server 模块：`verified_failure_detected`
- 初始化超时：`verified_timeout_detected`，耗时 3.5178 s

## 限制

最小调用只验证协议初始化、Tool List、Schema 和只读调用路径；它不证明业务结果科学正确，也不等于 HTTP 共享服务已可用。
