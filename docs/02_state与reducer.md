State 与 Reducer

State 是一份 TypedDict（或 Pydantic 模型），一次 invoke 内被所有节点共享。节点返回一个字典，里面只写自己要更新的字段，没提到的字段保持原值。

字段怎么被更新由 reducer 决定。默认 reducer 是覆盖：节点返回什么，字段就变成什么，旧值直接丢掉。默认覆盖在做循环图时很危险，因为后一轮会抹掉前一轮的结果。

用 typing.Annotated 给字段挂一个 reducer 函数，就能改变合并方式。写法是 Annotated[list[str], operator.add]，第二位就是 reducer，签名必须是 (旧值, 新值) -> 合并结果。langgraph.graph.message.add_messages 是官方写好的消息专用 reducer，除了追加还会把 dict 形式的消息转成消息对象，并按 message id 去重。

MessagesState 就是只含 messages 一个字段、且该字段已挂 add_messages 的现成 State，全文只有三行。可以继承它再加自己的字段。

还有两个边界要知道：多个并行节点同时写同一个没有 reducer 的字段，会抛 InvalidUpdateError，因为一步内只能有一个值；节点返回 None 表示这一步不更新任何字段。
