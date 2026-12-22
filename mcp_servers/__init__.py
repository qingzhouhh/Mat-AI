"""材料领域 MCP 工具服务器集合。

三个 server：literature（文献 RAG）、property（属性预测）、structure（成分解析）。
每个 server 用 FastMCP 暴露标准 tool contract，同时保留可直接调用的纯函数，
方便 agent 在进程内调用与单元测试。
"""
