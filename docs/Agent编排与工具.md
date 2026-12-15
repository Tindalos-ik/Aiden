# Agent 编排与工具

客服 Agent 基于 LangGraph 与 LangChain 构建，核心代码位于 [backend/app/agent](../backend/app/agent/) 和 [backend/app/services/tools](../backend/app/services/tools/)。整套编排采用确定性有向状态图：模型负责语义拆解、证据充分性判断与自然语言回复，服务端代码负责工具授权白名单、参数构造、可信身份注入与写操作门控。

## LangGraph 核心机制在项目中的用法

- **状态与局部更新**：`StateGraph(SupportState)` 在整轮图运行期间维护一份共享字典状态 [state.py](../backend/app/agent/state.py)。每个节点只需返回待修改字段的局部字典，LangGraph 自动合并回主状态。
- **`add_messages` Reducer**：`messages` 字段声明为 `Annotated[list[BaseMessage], add_messages]`。普通字段在节点返回时直接覆盖旧值，而 `messages` 通过 `add_messages` 按消息 ID 追加或更新，从而在同一轮运行中连续保留系统提示、历史消息、服务端合成的 `AIMessage(tool_calls=...)`、`ToolMessage` 与最终答复。
- **节点工厂模式**：需要模型或评估配置的节点通过工厂函数注入依赖（如 `make_recognize_intent(json_model)`、`make_generate(model)`），返回标准节点函数后再由 `build_support_graph()` 统一装配并编译。
- **双模型实例（[models.py](../backend/app/agent/models.py)）**：`create_models()` 同时构造两个 `ChatOpenAI` 客户端：
  - `model`：`temperature=0.2`、`streaming=True`、`max_tokens=800`，开启观测或评估时启用 `stream_usage=True`，用于证据评估和流式生成回答。
  - `json_model`：`streaming=False`，绑定 `response_format={"type": "json_object"}`，用于意图与实体结构化提取。
- **单工具 `ToolNode` 隔离**：[graph.py](../backend/app/agent/graph.py) 为静态注册表中的每个工具单独创建一个 `ToolNode([tool], handle_tool_errors=False)`，节点命名为 `run_<tool_name>`。结合 `InjectedState` 自动注入 `user_id`、`conversation_id`、`assistant_message_id` 与 `refund_authorized`，工具执行权限由图路由严格限定为单步单工具。

## `SupportState` 字段分组

[state.py](../backend/app/agent/state.py) 定义的 `SupportState(TypedDict, total=False)` 仅承载单轮图运行数据，不存放数据库 Session：

| 分组 | 关键字段 | 职责 |
| --- | --- | --- |
| 请求与身份 | `conversation_id`、`assistant_message_id`、`user_id` | 路由入口注入的可信身份边界，供工具通过 `InjectedState` 读取 |
| 消息序列 | `messages` | 经 `add_messages` 维护的完整消息流 |
| 多诉求调度 | `semantic_result`、`requests`、`request_index`、`request_results`、`completed_question`、`direct_reply`、`request_tool_start` | 最多 4 项有序诉求的逐项推进、偏移定位与结果冻结 |
| 工具白名单与缓存 | `allowed_tools`、`query_cache`、`pending_cache_key`、`cached_tool_hit` | 当前项允许调用的唯一工具、本轮同参结果缓存 |
| 订单核验 | `order_lookup_pending`、`order_lookup_mode`、`selection_order_no`、`authorized_order_no` | 列表选单、尾号匹配与两段式本人核单状态 |
| 对话退款 | `refund_context`、`refund_phase`、`refund_order_no`、`refund_reason`、`refund_order_facts`、`refund_policy_id`、`refund_policy_snapshot`、`refund_authorized`、`refund_pending` | 跨轮恢复退款进度与本轮 `order -> policy -> confirm` 核验链 |
| 证据与转人工 | `citations`、`low_confidence`、`request_low_confidence`、`retrieval_snapshots`、`handoff_requested`、`handoff_required`、`answer` | 知识引用、问题池记录、人工排队标记与最终正文 |

## 主图拓扑与条件流转

[graph.py](../backend/app/agent/graph.py) 中的 `build_support_graph(evaluation=None)` 装配了 9 个业务节点与 8 个单工具节点，编译名为 `aiden_support`（开启 Langfuse 时在编译出口挂载 `SupportCallbackHandler`）：

```mermaid
graph TD
    Start(["START"]) --> Load["load_context<br/>加载有限历史与上轮退款态"]
    Load --> Recognize["recognize_intent<br/>拆解 1~4 项有序诉求"]
    Recognize --> Route["route_intent<br/>服务端意图复核与单工具授权"]

    Route -->|"allowed_tools 非空"| Dispatch["dispatch_tool_call<br/>参数合成与缓存检查"]
    Route -->|"直接回复或澄清"| Finish["finish_request<br/>冻结单项结果并清空权限"]

    Dispatch -->|"命中本轮缓存"| After["after_tools<br/>订单选单或退款阶段推进"]
    Dispatch -->|"未命中缓存"| Tool["run_&lt;tool_name&gt;<br/>执行唯一单工具节点"]
    Dispatch -->|"评估拦截写工具或非法"| Finish

    Tool --> After
    After -->|"需继续核验或查政策"| Dispatch
    After -->|"本项调用了 search_faq"| Assess["assess_knowledge<br/>重排阈值与证据充分性闸门"]
    After -->|"本项工具已完成"| Finish

    Assess --> Finish
    Finish -->|"request_index &lt; len(requests)"| Route
    Finish -->|"全部诉求完成"| Gen["generate<br/>流式草稿与引用编号校验"]
    Gen --> Save["save_answer<br/>单事务落库正文/引用/转人工"]
    Save --> End(["END"])
```

四个条件路由函数的流转规则：

1. `route_after_intent`：`allowed_tools` 非空进入 `dispatch_tool_call`，否则直接进入 `finish_request`。
2. `route_dispatched_tool`：`cached_tool_hit` 为真直接跳至 `after_tools` 跳过工具执行；`len(allowed_tools) == 1` 时路由到 `_TOOL_NODE_BY_NAME[allowed_tools[0]]`；其余回退至 `finish_request`。
3. `route_after_tools`：`after_tools` 若开启了下一步查询（`allowed_tools` 非空）则返回 `dispatch_tool_call`；若当前项包含 `search_faq` 的 `ToolMessage` 则进入 `assess_knowledge`；其余进入 `finish_request`。
4. `route_next_request`：还有未处理诉求时回到 `route_intent`，全部处理完毕进入 `generate`。

## 意图识别与有序多诉求

定义位于 [intent.py](../backend/app/agent/intent.py) 与 [nodes/intent.py](../backend/app/agent/nodes/intent.py)。

### 1. 9 类意图与目标组合矩阵

模型输出必须满足 `SupportRequests`（Pydantic 校验，`requests` 长度为 `1..4`），且 `(intent, goal)` 必须命中服务端矩阵 `_REQUEST_GOALS`：

| `intent` | 允许的 `goal` | 典型对应能力 |
| --- | --- | --- |
| `order` | `order` | 查询本人订单列表或指定订单详情 |
| `logistics` | `logistics` | 查询本人指定订单包裹与物流轨迹 |
| `product` | `product` | 检索商品 FAQ 与规格知识 |
| `refund_return` | `policy`、`after_sale_status`、`ticket_status`、`create_ticket` | 退款退货政策、售后进度、工单进度、对话退款或引导页面申请 |
| `after_sales` | `policy`、`after_sale_status`、`ticket_status`、`create_ticket` | 售后政策、进度查询或登记售后工单 |
| `complaint` | `ticket_status`、`create_ticket` | 查询或登记投诉工单 |
| `human` | `ticket_status`、`other` | 查询工单或转接站内人工客服 |
| `smalltalk` | `smalltalk` | 日常对话，不调用业务工具 |
| `other` | `other` | 超出服务范围，直接引导澄清 |

除 `smalltalk` 外，识别置信度低于 `_MIN_INTENT_CONFIDENCE = 0.55` 或 `(intent, goal)` 非法时，服务端关闭工具权限并返回澄清回复。

### 2. 两步识别与原文溯源

`recognize_intent` 按以下顺序降低多轮历史干扰并防止幻觉拆单：

1. **当前消息优先**：首次仅向 `json_model` 传入本轮最后一条用户消息；格式校验失败重试一次，超出 4 项诉求时直接返回分批提示。
2. **按需补历史**：仅当历史消息超过 2 条，且存在上轮 `refund_context`、存在上轮规范订单列表、或首轮出现 `other`/`needs_clarification` 时，才携带非系统历史重新识别一次。
3. **多诉求原话校验**：拆出 2~4 项诉求时，每项的 `original_question_quote` 必须逐字作为子串存在于本轮用户原话中。
4. **写操作与人工原话校验**：转人工（`intent="human", goal="other"`）、非退款类登记工单（`goal="create_ticket"`）以及确认提交退款，均要求 `action_quote` 逐字存在于本轮原话。
5. **编号边界核对**：所有业务编号（`order_no`、`request_no`、`ticket_no`）通过 `_contains_exact_identifier()` 核验完整边界，避免把长编号中的局部数字误认成单号。

## 工具派发、参数合成与静态工具表

核心实现在 [nodes/tools.py](../backend/app/agent/nodes/tools.py) 和 [registry.py](../backend/app/services/tools/registry.py)。

### 服务端参数合成与本轮缓存

`dispatch_tool_call` 根据 `SupportState` 自行组装参数并生成带 `tool_calls` 的 `AIMessage`：

- 计算缓存键 `json.dumps([name, args], ensure_ascii=False, sort_keys=True)`，命中 `state["query_cache"]` 时直接构造缓存的 `ToolMessage` 并置 `cached_tool_hit=True`，免去重复查库或重复检索。
- 评估模式（`evaluation is not None`）默认拦截 `submit_after_sale` 和 `create_ticket` 并记入 `blocked_tools`；显式开启写入时强制校验隔离环境标志与 `eval_` 前缀隔离账号。
- 每轮最多尝试调用一次 `create_ticket`，多诉求中重复出现会被拦截。

### 8 个静态注册工具

| 工具名 | 源码位置 | 主要参数（带 `*` 为 `InjectedState` 注入） | 返回核心结构与职责 |
| --- | --- | --- | --- |
| `query_order` | [customer.py](../backend/app/services/tools/customer.py) | `user_id*`、`order_no?` | 查询本人指定订单或最近 5 笔订单及商品快照 |
| `query_logistics` | [customer.py](../backend/app/services/tools/customer.py) | `user_id*`、`order_no` | 查询本人指定订单的包裹与按时间排序的物流轨迹 |
| `search_faq` | [customer.py](../backend/app/services/tools/customer.py) | `question`、`category?` | 调用 `semantic_search` 执行融合检索与重排，返回 `[1..n]` 证据 |
| `query_after_sale` | [after_sale.py](../backend/app/services/tools/after_sale.py) | `user_id*`、`request_no?`、`order_no?` | 查询本人售后申请（双编号取交集，全空返回最近 5 条） |
| `query_refund_policy` | [after_sale_submit.py](../backend/app/services/tools/after_sale_submit.py) | `user_id*`、`order_no` | 仅返回本人订单当前生效的商家退款政策与 SHA-256 快照 |
| `submit_after_sale` | [after_sale_submit.py](../backend/app/services/tools/after_sale_submit.py) | `order_no`、`reason`、`policy_id`、`policy_snapshot`、`user_id*`、`conversation_id*`、`assistant_message_id*`、`refund_authorized*` | 校验单商品订单归属与上轮确认态，事务提交正式退款申请 |
| `create_ticket` | [ticket_create.py](../backend/app/services/tools/ticket_create.py) | `issue_type`、`description`、`user_id*`、`conversation_id*`、`assistant_message_id*` | 登记 `after_sales`/`complaint`/`human` 待处理工单 |
| `query_ticket` | [ticket_query.py](../backend/app/services/tools/ticket_query.py) | `user_id*`、`ticket_no?` | 查询本人指定工单或最近 5 条工单 |

注：[policy.py](../backend/app/services/tools/policy.py) 中的 `query_policy` 为未注册到 `SUPPORT_TOOLS` 的辅助工具。

## 订单选单授权与对话退款状态机

### 1. 两段式订单归属核验（[order_routing.py](../backend/app/agent/order_routing.py)、[order_selection.py](../backend/app/agent/order_selection.py)）

用户查询订单或物流时，`_semantic_route()` 按四类引用来源校验目标单号：

- **`explicit`**：本轮原话明确写出完整单号，直接放行查询。
- **`listed_selection` / `order_suffix`**：用户通过序号（如“第 2 单”）或尾号指代之前列出的订单。候选单号优先取本轮前序诉求已查出的列表，其次解析上轮规范格式订单列表。跨轮选单时先置 `order_lookup_pending=True` 无参调用 `query_order` 重新拉取本人近期订单，确认候选确实归属本人后写入 `authorized_order_no`，再于 `after_tools` 放行目标查询。
- **`latest`**：先无参查本人近期订单取首单写入 `authorized_order_no`，再继续查详情或物流。
- **缺省或歧义**：拉取本人近期 5 笔订单，按固定编号格式（`1. <order_no> — <商品摘要>`）回复候选列表供用户下一轮选择。

### 2. 对话退款跨轮确认机制（[refund.py](../backend/app/agent/refund.py)）

对话内办理正式退款入口为 `intent="refund_return"` 且 `goal="create_ticket"`。跨轮进度保存在助手消息的 `workflow_state["refund"]`，下一轮由 `load_context` 在连续对话边界恢复为 `refund_context`：

```mermaid
stateDiagram-v2
    [*] --> order: 缺单号，列出本人近期订单
    [*] --> reason: 已锁定单商品订单，缺原因
    order --> reason: 用户选定单商品订单
    order --> PageRedirect: 退货/换货或多商品订单<br/>返回 /app/service 预填链接
    reason --> policy: 用户给出原话退款原因
    policy --> confirm: 核验有效商家政策字面覆盖原因<br/>写入 policy_id 与 policy_snapshot
    policy --> ManualFallback: 无匹配生效政策<br/>登记 refund_policy_unavailable 并给页面链接
    confirm --> Submitted: 下轮原话精确回复“确认提交”<br/>服务端开放 submit_after_sale
    confirm --> reason: 提交时政策快照变化<br/>作废旧快照提示重新核验
    confirm --> Cancelled: 用户取消
    reason --> Cancelled: 用户取消
```

- **字面原因核验**：退款原因必须逐字取自本轮用户原话 `refund_reason_quote`（截断至 160 字），`_applicable_refund_policy()` 仅去除空白与标点后要求原因作为子串出现在有效商家退款政策 `content` 中。
- **强确认门槛**：次轮调用 `submit_after_sale` 前，服务端同时校验 `refund_context["stage"] == "confirm"`、`action_quote` 来自原话、以及数据库层 [service_workflow.py](../backend/app/persistence/mysql/service_workflow.py) 对前一条用户消息精确等于“确认提交”和政策快照一致性的复核。

## 知识证据闸门与引用强校验

### 1. 证据充分性闸门（[nodes/knowledge.py](../backend/app/agent/nodes/knowledge.py)）

每次 `search_faq` 执行完毕后，图路由进入 `assess_knowledge`，依次执行三道检查：

1. **检索状态与非空检查**：检索服务异常直接返回临时不可用提示；结果为空直接拒答并登记低置信度（`retrieval_low_confidence`）。
2. **重排分阈值过滤**：提取有限数值重排分最高值 `highest_score`，低于阈值（默认 `rag_settings.online_min_rerank_score = 0.35`，评估模式可覆盖）时拒答并登记 `retrieval_low_confidence`。
3. **模型证据充分性判定**：以无工具模式调用主模型输出 `{"sufficient": bool, "reason": str}`，仅当解析结果明确为 `sufficient is True` 时生成引用列表；否则拒答并登记 `generation_insufficient_knowledge`。

### 2. 流式草稿与引用编号校验（[nodes/answer.py](../backend/app/agent/nodes/answer.py)）

`generate` 按诉求顺序整合最终回复（多诉求自动附加 `【1】`..`【4】` 前缀）：

- **确定性模板短路**：直接回复、工具失败、退款提交成功、创建/查询工单、查无结果或无有效知识引用时，直接输出服务端固定模板。
- **跨诉求引用重编号与边置排序**：为每项知识诉求计算全局编号偏移 `offset`，重排为 `[offset + 1]..[offset + k]`；证据条数不少于 3 条时，通过 `_edge_ordered_results()` 将最高相关条目放首、次高相关条目放尾以缓解长上下文中间遗忘。
- **核验与纠偏**：流式输出 `support_answer_delta` 草稿后，用正则 `r"\[(\d+)\]"` 提取正文中的引用编号：
  - 含有效知识引用时，要求至少引用 1 条且全部编号落在本项允许集合内；任一违反即用拒答文案替换权威正文，并登记 `generation_missing_citation`。
  - 无知识引用时，自动清除模型误写的悬空 `[n]` 标记。
- **单事务收尾（[nodes/context.py](../backend/app/agent/nodes/context.py)）**：`save_answer` 在单个 MySQL 事务中调用 `finish_assistant_message()` 写入权威正文、已过滤的引用列表、检索快照、`workflow_state`、低置信度记录及人工转接队列变更。
