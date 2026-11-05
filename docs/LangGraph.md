# LangGraph：状态更新、条件边与客服流程

阅读顺序：[技术学习路线](技术学习路线.md) → [LangChain](LangChain.md) → 本文 → [Agent 实现详解](Agent实现详解.md)。网络协议见 [FastAPI](FastAPI.md)，知识处理见 [RAG](RAG.md)。示例只演示图机制，业务运行请对照源码入口。

## 1. 用图表达有分支的过程

一条客服消息需要读取历史、理解诉求、核对权限、查询业务数据、检查证据、生成答复并保存。有些步骤固定，有些按结果选择下一步。LangGraph 使用节点、边和 State 表达这些关系。

- **节点：** 读取当前状态，执行工作，返回更新。
- **固定边：** 指定节点完成后的下一站。
- **条件边：** 调用选择函数，按状态映射到下一站。
- **State：** 节点之间共享的运行数据。
- **编译：** 把图定义装配成可调用对象。

[requirements.txt](../backend/requirements.txt) 声明 `langgraph>=0.2.60,<2.0`。Aiden 使用固定业务条件编排多诉求流程；工具调用由服务端合成，模型负责理解和表达。当前图未采用自主 ReAct 循环或动态 MCP 发现。

## 2. State 与局部更新

普通字段通常由节点返回的新值覆盖。带 reducer 的字段按指定函数合并。节点只需返回本次修改的字段，其他字段保留。

[SupportState](../backend/app/agent/state.py) 定义：

```python
messages: Annotated[list[BaseMessage], add_messages]
```

`add_messages` 按消息 ID 合并，新 ID 加入列表，同 ID 可替换已有消息。普通字段如 `request_index` 没有这条 reducer，节点需明确返回新的索引。`TypedDict(total=False)` 描述逐步填入的字段类型，默认值和业务校验仍由实现负责。

### 可独立阅读的内存图

下例只去除字符串首尾空白，并在有正文时生成内存结果：

```python
"""演示局部状态更新与条件边，不访问外部服务。"""
from typing import TypedDict
from langgraph.graph import END, START, StateGraph

class DemoState(TypedDict, total=False):
    """保存输入 text 和生成后的 result。"""
    text: str
    result: str

def normalize(state: DemoState) -> dict:
    """读取 state 的 text，返回去除首尾空白后的更新。"""
    return {"text": state["text"].strip()}

def reply(state: DemoState) -> dict:
    """根据 state 的规范化 text 生成 result。"""
    return {"result": "收到：" + state["text"]}

def route(state: DemoState) -> str:
    """按 state 的 text 是否为空选择 reply 或结束。"""
    return "reply" if state["text"] else "finish"

builder = StateGraph(DemoState)
builder.add_node("normalize", normalize)
builder.add_node("reply", reply)
builder.add_edge(START, "normalize")
builder.add_conditional_edges("normalize", route, {"reply": "reply", "finish": END})
builder.add_edge("reply", END)
graph = builder.compile()
result = graph.invoke({"text": "  示例  "})
```

`normalize` 返回后，条件函数读取更新后的 text。有正文进入 reply，空白输入直接结束。reply 仅更新 result，已规范化 text 仍保留在最终状态中。

## 3. 节点函数、节点工厂与编译

`add_node()` 注册工作函数，`add_edge()` 添加固定转移，`add_conditional_edges()` 注册选择函数和映射。选择函数读取 State 并返回下一站标记。

项目中的 `make_recognize_intent(json_model)`、`make_dispatch_tool_call(evaluation)` 等是节点工厂：先接收依赖，再返回实际节点函数。这样的组织把模型客户端、历史来源、保存方式与单次运行数据分开。

[graph.py](../backend/app/agent/graph.py) 的 `build_support_graph()` 创建模型与各节点，为静态工具分别建立 `ToolNode`，最后 `compile(name="aiden_support")`。配置启用观测时，编译对象通过 `with_config()` 绑定回调。在线入口每条需要生成的消息构建一次图；编译阶段不执行订单查询或创建业务表。

## 4. Aiden State 的字段职责

| 字段组 | 主要字段 | 谁维护 |
| --- | --- | --- |
| 请求定位 | conversation_id、assistant_message_id、user_id | HTTP 入口传入认证身份与消息定位 |
| 有序诉求 | requests、request_index、request_results | 识别、逐项路由和收尾节点 |
| 当前授权 | allowed_tools、authorized_order_no、order_lookup_pending | 服务端路由及工具后处理 |
| 退款阶段 | refund_phase、refund_reason、refund_policy_id、refund_policy_snapshot、refund_authorized | 退款核单、政策和确认流程 |
| 调用记录 | messages、query_cache、pending_cache_key | 消息 reducer、派发和后处理 |
| 回答与保存 | answer、citations、low_confidence、retrieval_snapshots、refund_pending | 证据、生成与保存节点 |

State 内使用普通数据，不保存 SQLAlchemy Session。节点用短数据库操作取得数据，关闭 Session 后再等待模型。数据归属仍在工具和仓储层按可信 `user_id` 过滤。

## 5. 项目的主图

```mermaid
graph TD
    Start["START"] --> Load["load_context"]
    Load --> Recognize["recognize_intent"]
    Recognize --> Route["route_intent 当前项授权"]
    Route -->|有权限| Dispatch["dispatch_tool_call"]
    Route -->|直接答复| Finish["finish_request"]
    Dispatch -->|执行| Tool["run 工具节点"]
    Dispatch -->|缓存| After["after_tools"]
    Dispatch -->|拒绝| Finish
    Tool --> After
    After -->|继续查询| Dispatch
    After -->|知识结果| Assess["assess_knowledge"]
    After -->|本项完成| Finish
    Assess --> Finish
    Finish -->|下一项| Route
    Finish -->|全部完成| Generate["generate"]
    Generate --> Save["save_answer"]
    Save --> End["END"]
```

图中的工具节点归纳八个具体 `run_<name>` 节点；可选路径由以下条件函数选择：

| 条件函数 | 读取条件 | 下一站 |
| --- | --- | --- |
| `route_after_intent` | 是否有工具权限 | dispatch_tool_call / finish_request |
| `route_dispatched_tool` | 缓存命中、唯一白名单、静态工具映射 | after_tools / 对应工具 / finish_request |
| `route_after_tools` | 是否继续查询、当前项是否有知识结果 | dispatch_tool_call / assess_knowledge / finish_request |
| `route_next_request` | 索引是否仍在请求列表范围 | route_intent / generate |

`generate → save_answer → END` 是固定收尾链。

## 6. 有序多诉求与同项连续查询

`make_recognize_intent()` 输出最多四项，保持本轮用户表达顺序。每项记录实际字段 `cofidence`、业务目标、补全问题、原话片段及编号。`route_intent()` 每次处理 `requests[request_index]`。

`finish_request()` 将当前项工具事实、引用、检索快照、澄清或受控失败冻结到 `request_results`，清空本项权限并推进索引。某项查无结果或需要澄清仍占据自己的回答位置。未捕获异常会传播到路由的 error 处理。

同项也可多次经过派发：

- 查最近一单物流：本人订单查询确定首笔，再查物流。
- 历史候选选择：重查本人近期订单核对所选目标，再读取详情/物流。
- 单商品退款：核本人订单及原因，再查当前有效政策；跨轮确认后提交。

这些转移由 `after_tools()`、[order_selection.py](../backend/app/agent/order_selection.py)、[refund.py](../backend/app/agent/refund.py) 的业务分支决定。下一项引用本轮前项的规范订单列表时，路由可使用已冻结候选。

`query_cache` 复用本轮相同工具名和参数的结果，命中时合成关联消息并进入 after_tools。缓存实现没有只读工具过滤；副作用去重仍由退款/工单持久层负责。

## 7. 单工具 ToolNode 与可信上下文

[registry.py](../backend/app/services/tools/registry.py) 注册八个静态工具。每个执行节点只有一个工具，配置 `handle_tool_errors=False`；派发节点仅在唯一合法白名单下构造 `AIMessage.tool_calls`。

`ToolNode` 读取调用，执行工具，生成关联 `ToolMessage`。`InjectedState("user_id")` 等字段由图传入，模型不填写身份。工具内部将已捕获故障转换为受控 JSON error，未捕获异常继续向上传播。

退款写入还要求已保存的确认上下文、本轮精确“确认提交”、当前政策快照和 SQL 事务复核。工单、退款申请和会话人工队列分别有独立业务处理，详见 [tools](tools.md) 与 [售后与工单](售后与工单.md)。

## 8. 三层流式事件

1. **模型流：** `make_generate()` 调用 `model.astream()`，抽取可显示正文。
2. **图事件：** 节点派发 `support_answer_delta`；`astream_events(version="v2")` 还产生节点、模型、工具执行事件。
3. **HTTP SSE：** [conversations.py](../backend/app/api/routes/conversations.py) 只将 generate 内该自定义事件转为 delta；受控进度经 [sse.py](../backend/app/api/sse.py) 的 `progress_payload()` 转为 progress。

保存节点完成后才发送带正文与引用的 final。客户端以 final 替换 delta 草稿；正常结束 done，失败 error。当前事件为 start/progress/delta/final/handoff/done/error，后端没有独立 citations 事件。

生成时引用缺失或越界可改变最终正文，草稿已实时显示。排查时分别看模型片段、图执行事件和 SSE，避免把任意模型事件直接当浏览器输出。

## 9. 跨请求历史如何保存

当前图编译没有配置 checkpointer。跨请求数据由 MySQL 管理：

1. `create_message_pair()` 原子保存用户原文和助手占位。
2. `recent_messages()` 按归属和字符预算读取有限历史，`make_load_context()` 转为消息并恢复上一条助手的退款阶段。
3. 图处理后，`make_save_answer()` 调 `finish_assistant_message()` 保存最终正文、引用、快照和必要状态。
4. 下一轮重新读取数据库，创建新的图运行。

相同 `clientMessageId` 与原文的完成请求直接重放 `start → final → done`。错误/中断重生成仅限最新用户轮等条件，图不会从某个已执行节点自动续跑。

取消未保存请求时用空正文 stopped 收尾，草稿不落库；终态闸门保护已保存 complete。取消不撤销工具先前已提交的业务写入。源码见 [chat.py](../backend/app/persistence/mysql/chat.py) 与 [context.py](../backend/app/agent/nodes/context.py)。

## 10. 阅读与排查路径

| 现象 | 检查入口 |
| --- | --- |
| 没进入工具 | route_intent 权限 → route_after_intent → dispatch 参数条件 |
| 同项反复核单 | after_tools、order_lookup_mode、order_selection 的候选复核 |
| 历史确认未识别 | load_context 的 refund_context → recognize_intent 的历史条件 |
| 知识拒答 | assess_knowledge → make_generate 引用校验 |
| 有草稿，无最终正文 | generate → save_answer → 路由 on_chain_end 与数据库终态 |
| 评估不写数据库 | build_support_graph(evaluation=...) 的历史/保存替换及写入闸门 |

评估默认禁止业务写工具；启用写评估还要求隔离环境和 eval_ 账号。进一步学习持久化 checkpoint、interrupt、time travel 时，可从官方 [概览](https://docs.langchain.com/oss/python/langgraph/overview)、[Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)、[持久化](https://docs.langchain.com/oss/python/langgraph/persistence) 阅读，并与当前 MySQL 消息生命周期分别理解。
