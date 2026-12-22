MCP 是什么

MCP 全称 Model Context Protocol，是一个让模型访问外部能力的标准协议，由 Anthropic 提出。它要解决的问题是：过去每接一个工具都要为某个框架写一遍适配代码，换个框架重写一遍；有了 MCP，工具做成一个独立进程，任何支持 MCP 的客户端都能接。

架构分三块：Host 是宿主应用（比如 IDE 里的助手），Client 负责和服务器握手、转发请求，Server 是提供工具或数据的一方。传输方式主要两种，本地用 stdio 走标准输入输出，远程用 HTTP。

一个 Server 可以暴露三类东西：tools（可被调用的函数）、resources（可读取的数据）、prompts（预设模板）。LangChain 侧用 langchain-mcp-adapters 把远程工具转成 LangChain 的 Tool 对象，再用 MultiServerMCPClient 同时连多个服务器，拿到的工具列表能直接交给模型。

版本上有个坑：langchain-mcp-adapters 0.3.2 硬锁 mcp 小于 2.0.0，所以只能装 1.30 这类 1.x 版本。1.x 里服务端用 FastMCP，字段名是驼峰风格；2.0 改成了 MCPServer，写法不通用，照 2.x 文档写 1.x 代码必然报错。
