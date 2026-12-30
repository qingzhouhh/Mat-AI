# MCP 集成审计

- 注册基线：7 Servers / 44 Tools
- 与历史 7 / 44 基线一致：True
- 隔离 STDIO 已验证：7 个 Server，44 个 Tool
- HTTP 共享服务：`requires_live_service`，未启动或重启

| Server | 基线工具数 | STDIO 实际 | STDIO 状态 | HTTP 实时状态 |
| --- | --- | --- | --- | --- |
| materials-literature | 2 | 2 | verified | requires_live_service |
| materials-property | 6 | 6 | verified | requires_live_service |
| materials-structure | 3 | 3 | verified | requires_live_service |
| materials-calc | 13 | 13 | verified | requires_live_service |
| materials-document | 10 | 10 | verified | requires_live_service |
| matcurvs | 6 | 6 | verified | requires_live_service |
| materials-eln | 4 | 4 | verified | requires_live_service |

## Trace 与错误传播

`trace_id` 是否存在于最小调用响应：{'materials-literature': False, 'materials-property': False, 'materials-structure': False, 'materials-calc': False, 'materials-document': False, 'matcurvs': False, 'materials-eln': False}。缺失时报告为 `false`，没有人工补写假 Trace ID。错误传播、异常退出和超时证据见 `CONNECTION_TEST_EVIDENCE.json`。
