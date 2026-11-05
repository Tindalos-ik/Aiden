# Aiden 后端 Agent 实现详解

阅读顺序：[技术学习路线](技术学习路线.md) → [LangChain](LangChain.md) → [LangGraph](LangGraph.md) → 本文。HTTP 入口见 [FastAPI](FastAPI.md)，工具契约见 [tools](tools.md)，检索见 [RAG](RAG.md)、[Milvus](Milvus.md)，存储见 [数据层](数据层.md)。本文依据当前源码解释调用过程，场景和事件样例均为教学材料。

## 1. 从基础对象理解一次请求

**聊天会话**是 MySQL 中有所有者的 Conversation；**一轮消息**包含用户原文和对应助手回答；**图运行**是处理这一轮请求的 LangGraph 执行。三者分别承担业务容器、消息记录和流程编排职责。

`SupportState` 是图节点共享的工作数据。它保存身份、历史消息、有序诉求、当前权限、工具结果和最终回答，不承担跨请求长期记忆。`messages` 使用 `add_messages`，按消息 ID 合并；普通字段由节点返回的更新覆盖。`TypedDict(total=False)` 允许字段逐步填入，不自动执行完整业务校验。

节点工厂如 `make_recognize_intent(json_model)` 先接收依赖，再返回实际执行的节点函数；`build_support_graph()` 将节点与条件边装配成图。模型承担语义理解、证据评估和表达，服务端承担工具选择、参数构造和授权。当前采用固定业务图，未采用模型自主选择工具的 ReAct 或动态 MCP 发现。

### 从用户问题观察状态

教学问题：“查一下订单 A100 的物流，也想知道退款申请规则。”A100 是示例编号。

| 时点 | 工作数据变化 | 核验依据 |
| --- | --- | --- |
| 入口 | 写入 `user_id`、`conversation_id`、`assistant_message_id` | Cookie 身份、会话归属、已创建消息对 |
| 识别 | `requests` 按原话顺序保存物流和规则两项，索引为 0 | JSON schema、多项原话片段 |
| 第一项授权 | 核对订单来源，开放物流或前置订单查询 | 当前原文、受信候选及本人 SQL 查询 |
| 第一项收尾 | 冻结事实、清空本项权限、推进索引 | `finish_request()` |
| 第二项执行 | `search_faq` 读取知识，进入 `assess_knowledge` | 检索状态、重排分与证据充分性 |
| 生成保存 | 按项生成草稿、校验引用、保存最终正文 | `make_generate()`、`make_save_answer()` |
| 返回浏览器 | `final` 替换草稿，再结束事件流 | 保存节点完成事件 |

目标不足、查无结果、受控工具错误或知识不足可作为单项结果保留。未捕获异常会中断整图，由路由处理流内错误。

## 2. 入口到最终结果

入口为 [conversations.py](../backend/app/api/routes/conversations.py) 的 `stream_message()`：

1. `current_actor()` 验证 Cookie 且要求普通用户角色；仓储核对会话归属。
2. 校验 `text`，`create_message_pair()` 在同一事务内保存用户消息和助手 `streaming` 占位。
3. 先发送 `start`。完成请求可直接重放；需生成时检查模型配置并构建图。
4. 图加载有限历史，识别最多四项诉求，逐项授权和执行。
5. 生成节点发布未完成引用核验的 `delta` 草稿。
6. `save_answer` 保存最终正文、引用及相关状态后，路由发送 `final`；必要时发送 `handoff`，正常结束发送 `done`。
7. 配置或执行失败发送 `error`；取消时执行消息状态收尾。

数据库用户消息保存原文，`completed_question` 只用于本轮理解与回答。数据库 Session 不进入 State，也不跨模型 `await` 持有。

## 3. 模块与职责

| 功能 | 文件与入口 | 产生的结果 |
| --- | --- | --- |
| HTTP 生命周期 | [conversations.py](../backend/app/api/routes/conversations.py)：`stream_message` | SSE、重放、错误和取消收尾 |
| 身份与角色 | [deps.py](../backend/app/api/deps.py)：`current_identity`、`current_actor`、`current_staff` | 可信用户身份或 HTTP 错误 |
| 模型客户端 | [models.py](../backend/app/agent/models.py)：`create_models` | 流式答复模型、非流式 JSON 模型 |
| 图与 State | [graph.py](../backend/app/agent/graph.py)：`build_support_graph`；[state.py](../backend/app/agent/state.py)：`SupportState` | 节点、条件转移、运行字段 |
| 历史与保存 | [nodes/context.py](../backend/app/agent/nodes/context.py)：`make_load_context`、`make_save_answer` | 有限消息、退款上下文、最终持久化 |
| 拆分与授权 | [nodes/intent.py](../backend/app/agent/nodes/intent.py)：`make_recognize_intent`、`route_intent` | 有序请求及当前项白名单 |
| 派发与后处理 | [nodes/tools.py](../backend/app/agent/nodes/tools.py)：`make_dispatch_tool_call`、`after_tools` | 合成调用、缓存复用、连续查询 |
| 知识核验 | [nodes/knowledge.py](../backend/app/agent/nodes/knowledge.py)：`make_assess_knowledge` | 可引用证据或受控拒答 |
| 单项冻结 | [nodes/request.py](../backend/app/agent/nodes/request.py)：`finish_request` | `request_results`、下一项索引 |
| 最终生成 | [nodes/answer.py](../backend/app/agent/nodes/answer.py)：`make_generate` | 按项正文、引用、退款待确认状态 |
| 订单与退款 | [order_routing.py](../backend/app/agent/order_routing.py)、[order_selection.py](../backend/app/agent/order_selection.py)、[refund.py](../backend/app/agent/refund.py) | 核单、候选选择、政策与确认阶段 |
| 消息事务 | [chat.py](../backend/app/persistence/mysql/chat.py) | 消息对、有限历史、终态保护 |

## 4. 图如何执行

```mermaid
graph TD
    Start["START"] --> Load["load_context"]
    Load --> Recognize["recognize_intent"]
    Recognize --> Route["route_intent"]
    Route -->|获准| Dispatch["dispatch_tool_call"]
    Route -->|无工具| Finish["finish_request"]
    Dispatch -->|执行| Tool["对应 run 工具节点"]
    Dispatch -->|缓存| After["after_tools"]
    Dispatch -->|拒绝| Finish
    Tool --> After
    After -->|继续查询| Dispatch
    After -->|知识结果| Assess["assess_knowledge"]
    After -->|已处理| Finish
    Assess --> Finish
    Finish -->|还有诉求| Route
    Finish -->|处理完毕| Generate["generate"]
    Generate --> Save["save_answer"]
    Save --> End["END"]
```

图中工具方框归纳八个 `run_<工具名>` 节点；每个节点实际为 `ToolNode([tool], handle_tool_errors=False)`。四个条件函数分别是 `route_after_intent`、`route_dispatched_tool`、`route_after_tools`、`route_next_request`。`generate` 的唯一出边通往 `save_answer`。

同项连续查询由服务端条件控制，例如查本人订单后查物流或退款政策。多项循环通过 `requests`、`request_index`、`request_results` 维护顺序。收尾冻结本项工具事实、引用、检索快照、低置信度信息与直接答复，再处理下一项；最终生成按原顺序组合。

## 5. 模型配置与结构化识别

[settings.py](../backend/app/config/settings.py) 加载运行配置；[models.py](../backend/app/agent/models.py) 的 `model_configuration_error()` 检查 `OPENAI_API_KEY` 和 `OPENAI_MODEL`。配置缺失发送错误，不产生固定业务答案。文档示例不得填写实际密钥。

`create_models()` 创建温度 0.2、最大 800 tokens 的流式答复客户端，以及关闭流式、绑定 `response_format={"type":"json_object"}` 的识别客户端。客户端构造不发请求。兼容接口对思考字段和 usage 的支持应按供应商核对；源码针对服务端合成工具历史缺少 `reasoning_content` 的兼容问题说明了 `OPENAI_THINKING_MODE=disabled`，不要求所有供应商统一使用该值。

识别使用 [intent.py](../backend/app/agent/intent.py) 的 `MULTI_REQUEST_PROMPT` 和 `SupportRequests` / `SupportRequest`，以 JSON mode 加显式 Pydantic 校验完成结构化识别。

- 先仅输入本轮原话，非法 JSON 或 schema 不符重试一次；超四项要求分批，不截断结果。
- 当 `len(messages)>2` 且存在退款上下文、上一轮规范订单列表，或任一项为 `other` / 需澄清时，带有限历史再识别。历史结果解析失败保留当前原话识别结果；模型调用异常仍可传播。
- 多项的 `original_question_quote` 必须逐字来自本轮原文，否则整轮拒绝该拆分。
- `intent` 九选一，`goal` 为固定目标；`cofidence` 是实际契约拼写，范围 0 到 1。非闲聊低于 0.55 时关闭业务工具；通过分数检查后继续核对来源与授权。

完整字段、目标映射和历史条件见 [语义识别与意图路由前置层](语义识别与意图路由前置层.md)。

## 6. 工具、身份和缓存

[registry.py](../backend/app/services/tools/registry.py) 的 `SUPPORT_TOOLS` 静态登记：

| 工具 | 实现文件 | 业务边界 |
| --- | --- | --- |
| `query_order`、`query_logistics` | [customer.py](../backend/app/services/tools/customer.py) | 本人订单、包裹和轨迹 |
| `search_faq` | [customer.py](../backend/app/services/tools/customer.py) → [retrieval.py](../backend/app/services/rag/retrieval.py) | 公共知识候选回 MySQL 取有效正文，再精排与核验 |
| `query_after_sale` | [after_sale.py](../backend/app/services/tools/after_sale.py) | 本人售后申请 |
| `query_refund_policy`、`submit_after_sale` | [after_sale_submit.py](../backend/app/services/tools/after_sale_submit.py) | 当前商家政策、受控退款申请 |
| `create_ticket` | [ticket_create.py](../backend/app/services/tools/ticket_create.py) | 本轮动作原话授权的工单登记 |
| `query_ticket` | [ticket_query.py](../backend/app/services/tools/ticket_query.py) | 本人工单 |

服务端只在唯一白名单合法时合成 `AIMessage.tool_calls`；`InjectedState` 注入认证身份等字段，工具返回 JSON 字符串与关联 `ToolMessage`。SQL 以认证身份检查数据归属。

`query_cache` 用本轮 `name+args` 保存已执行结果，命中时合成调用关系并进入后处理，覆盖范围包含注册的读写工具。消息重试、退款申请与工单写入的幂等分别由持久层实现，缓存只负责本轮结果复用。

工具捕获后转换的 `status=error` 属受控结果；`status=ok, found=false` 表示空业务结果。`handle_tool_errors=False` 允许未捕获异常传播到流式路由，两种失败路径应分别排查。

## 7. 业务链路与可信边界

### 订单、物流和列表选择

`_semantic_route()` 校验订单号是否来自本轮原文，或能否绑定最近规范订单列表中的唯一候选。`reference_quote` 必须来自本轮；序号和尾号按各自字段处理，尾号需要唯一匹配。缺少目标可先列本人近期最多五笔订单。

历史列表选择先重新查询本人近期订单，由 `_order_lookup_result()` 复核后开放后续工具。本轮前项已经核验的列表可供后项物流选择使用。显式订单号查物流时，工具自身仍按当前用户核验订单。

### 知识咨询

`product/policy → search_faq → 检索 → assess_knowledge → finish_request → generate → save_answer`。检索采用 Milvus 召回、MySQL 有效性过滤及精排，故障不静默改成 MySQL `LIKE`。证据节点区分空召回、分数不足、模型判定证据不足与服务错误。

生成阶段重编全轮引用编号，校验回答至少含引用且使用编号属于允许集合；缺失或越界可替换为拒答。这条检查不提供逐事实语义证明。实时草稿已经对浏览器可见，最终替换无法消除此前暴露。

### 退款、工单与人工队列

`refund_return + create_ticket` 的目标枚举进入退款专用流程。单商品退款先核本人订单和用户原因，再通过 `query_refund_policy` 读取 `preview_request()` 提供的当前有效商家政策。原因与政策去空白、标点后做子串匹配；近义表述可能漏匹配，否定或排除条款中的包含也可能误匹配，最终申请仍待员工审核。

通过后生成固定确认话术，将订单、原因、政策 ID 和快照随助手正文保存到 `workflow_state`。下一轮图核对确认上下文；写入层另要求用户原文去首尾空白后精确为“确认提交”，并复核本人订单、商品、当前政策及完整快照。同 ID 政策内容变化也使旧确认失效；回复“重新核验”后重新查单、查政策并再次确认。

退货、换货及多商品订单核单后引导到 `/app/service` 选择具体商品。对话与页面提交均要求有效政策；缺少覆盖政策时记录 `refund_policy_unavailable` 并提供核对路径。

`create_ticket` 只登记待处理工单，人工队列由独立状态变更负责。明确人工诉求在保存回答事务中将会话转为 `waiting`；员工通过 HTTP 接待和页面刷新，当前没有 WebSocket 实时推送。退款申请创建后待审核，审核通过不代表外部支付退款到账。细节见 [售后与工单](售后与工单.md)。

## 8. 历史、重试与保存

登录会话保存 Cookie 令牌对应的服务端登录记录；聊天会话按用户拥有。`create_message_pair()` 锁会话行，原子创建用户消息和助手占位，使用 `clientMessageId` 关联重试：同键不同原文拒绝；完成记录重放；生成中记录拒绝并发重发。错误/中断记录仅在仍属最新用户轮、会话处于 bot 且没有其他生成消息时允许重新生成，复用用户消息。

`recent_messages()` 排除助手占位，按最新消息消耗字符预算再反转为时间正序。`Settings` 默认最多 16 条、单条 2000 字符、总 12000 字符；这些可在 Settings 中调整，当前未由环境变量读取，且均为字符预算。图没有摘要节点或持久化 checkpointer，跨请求上下文及退款阶段来自 MySQL。

`finish_assistant_message()` 只更新 `streaming` 行；最终正文、引用、检索快照、低置信度记录及必要的人工状态同事务保存。`messages.workflow_state` 不随普通消息 API 返回。

## 9. SSE、取消与最终正文

`astream_events(version="v2")` 的事件由 [sse.py](../backend/app/api/sse.py) 编码。协议事件如下：

| 事件 | 数据 | 含义 |
| --- | --- | --- |
| `start` | `messageId` | 已确定助手消息行 |
| `progress` | `stage`、`message` | 受控阶段和顶层工具进度，不含原始参数/结果 |
| `delta` | `text` | 仅来自 generate 内 `support_answer_delta` 的未核验草稿 |
| `final` | `text`、`citations` | save_answer 完成后的权威正文与引用 |
| `handoff` | `{}` | 最终保存已提交人工队列变更 |
| `done` | `{}` | 正常结束 |
| `error` | `error` | 配置或执行失败，与 done 互斥 |

当前后端没有单独 `citations` 事件。完成重放只发送 `start → final → done`，不重新运行图。以下仅说明编码：

```text
event: final
data: {"text":"已保存的最终回答","citations":[]}

```

前端必须用 final 替换草稿。浏览器取消后，服务端对未获得保存结果的运行用空正文 `stopped` 收尾，草稿不落库；仓储终态闸门保护已提交 complete。已提交的业务写入继续存在，供应商停止生成/计费取决于其接口行为。断开的连接仅执行数据库收尾。

## 10. 源码阅读与排查

1. HTTP 状态失败：看 `deps.py`、请求 schema、会话归属和 `create_message_pair()` 冲突。
2. 未调用工具：看识别字段、原话来源、`route_intent()` 白名单和派发参数条件。
3. 连续查单：看 `order_routing.py`、`order_selection.py`、`after_tools()` 的服务端分支。
4. 知识拒答：依次查检索状态、证据闸门和生成引用校验，区分服务故障与证据不足。
5. 退款被拒：查上一条已保存确认、当前原文、政策完整快照和 `submit_request()`。
6. 草稿后无 final：查生成异常、保存事务、取消收尾及数据库终态。

主题分类与可观测性有独立路由；主题分类器尚未接入在线识别节点。摘要记忆、持久化图断点和完整对话退换货办理的目标设计见 [Aiden](Aiden.md)。评估入口 `build_support_graph(evaluation=...)` 可替换历史/保存边界，默认关闭业务写工具；启用写评估需隔离环境与 eval_ 账号。
