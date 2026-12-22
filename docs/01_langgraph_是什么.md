LangGraph 是什么

LangGraph 是 LangChain 团队做的「有状态图执行引擎」，用来编排多步、可循环的 LLM 流程。核心只有四个概念：State（一份可被所有节点读写的共享数据）、Node（普通函数，收 state、返回要更新的字段）、Edge（下一跳走哪里，分普通边和条件边）、compile（把声明好的图编译成可执行对象）。

和 LangChain 早期的 Chain 最大的区别是：Chain 只能往前走，一次到底；LangGraph 允许成环，也就是允许循环、允许回头、允许失败重试。所有需要「模型自己决定再调一次工具」的 Agent，本质上都是一个环。

一张图编译出来的对象提供 invoke、stream、ainvoke 等方法，和图外面传进去的 checkpointer 配合，就能把每一步的状态存档，支持中断后恢复。

LangGraph 只依赖 langchain-core，不依赖 langchain。装 langgraph 不会自动装上 agent 封装、提示词模板那些东西。新版 LangChain 的 create_agent 内部就是建一张 StateGraph 然后 graph.compile()，所以学 LangGraph 等于直接看底层。
