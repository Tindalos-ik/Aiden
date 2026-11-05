# Aiden 客服工具：契约、授权与执行

阅读入口：[LangChain](LangChain.md) 的工具基础 → 本文 → [Agent 实现详解](Agent实现详解.md)。语义输入见 [语义识别与意图路由前置层](语义识别与意图路由前置层.md)，业务 API 见 [售后与工单](售后与工单.md)，检索见 [RAG](RAG.md)。

## 1. 工具的三个组成部分

工具包含名称、参数 schema 和执行函数。`@tool` 将 Python 函数包装成 LangChain `BaseTool`；本项目工具在后端进程内执行，内部再访问 MySQL 或检索服务。HTTP 路由负责网络入口，工具负责图中的业务能力，两者层级不同。

框架可通过 `bind_tools()` 把工具描述提供给模型。Aiden 当前采用服务端静态注册与意图白名单：识别模型输出受限语义，服务端合成 `AIMessage(tool_calls=...)`，单工具 `ToolNode` 执行并产生同一 `tool_call_id` 的 `ToolMessage`。当前没有模型自主 ReAct 规划、MCP Server 或动态工具发现。

`InjectedState` 将图中身份、会话和助手消息等字段注入工具，不放入让模型填写的业务参数。它解决上下文传递；数据授权还依赖 SQL 归属和事务复核。

| 层次 | 问题 | 代码 |
| --- | --- | --- |
| 静态注册 | 系统有哪些能力 | [registry.py](../backend/app/services/tools/registry.py)：`SUPPORT_TOOLS` |
| 本项授权 | 当前请求允许哪个能力 | [nodes/intent.py](../backend/app/agent/nodes/intent.py)：`route_intent` |
| 参数派发 | 工具参数来自哪里 | [nodes/tools.py](../backend/app/agent/nodes/tools.py)：`make_dispatch_tool_call` |
| 工具与仓储 | 当前身份能否读写这些数据 | [services/tools](../backend/app/services/tools/)、[MySQL 仓储](../backend/app/persistence/mysql/) |

## 2. 从白名单到工具结果

1. `route_intent()` 复核当前项的固定意图/目标组合、置信度、原话及业务阶段。
2. 派发要求白名单恰好一个且已注册；参数由已核验 State 构造。
3. 未命中缓存时合成调用，图选择 `run_<name>` 节点。
4. 每个节点为 `ToolNode([tool], handle_tool_errors=False)`，注入可信上下文后执行。
5. 工具在短 Session 内取得普通业务数据，返回 JSON 字符串；不向模型传 ORM、连接或原始异常。
6. `after_tools()` 记录结果、收回权限；核单、政策等分支可授权下一次确定查询。
7. `finish_request()` 冻结本项事实，图处理下一项，最终按顺序回答并保存。

`status=ok, found=false` 表示没有匹配业务数据；知识空结果使用 `results`，退款政策使用 `policies`。工具自己捕获并转换的 `error` 是受控结果；未捕获异常会从 `ToolNode` 传播，使整图进入 SSE error。

### 本轮缓存的准确含义

派发以排序后的 `name+args` JSON 为键，复用 `query_cache` 中已执行结果；命中时合成调用及关联结果，直接进入 `after_tools`。缓存仅存于本轮图，覆盖已执行的注册读写工具。消息重试、退款申请与工单写入的幂等分别由持久层实现。

## 3. 八个静态工具的完整导航

| 工具与位置 | 业务参数 | 主要返回内容 | 约束 |
| --- | --- | --- | --- |
| [customer.py](../backend/app/services/tools/customer.py)：`query_order` | 可选 `order_no` | `status`、`found`、`orders`；状态、金额、币种、时间、购买时商品快照 | 本人订单；省略编号最近最多五笔；编号最长 64 |
| 同文件：`query_logistics` | 必填 `order_no` | `found`、`shipments`；包裹、承运商、运单、状态和按时间排列的轨迹 | 先查本人订单；有订单无包裹与未找到订单区分 |
| 同文件：`search_faq` | `question`，工具签名另支持可选 `category` | `results`；编号、知识块、来源、正文、精排分 | 在线派发只传补全问题；工具问题最长 500 字符；公共知识无用户过滤 |
| [after_sale.py](../backend/app/services/tools/after_sale.py)：`query_after_sale` | 可选 `request_no`、`order_no` | 本人申请类型、状态、原因、金额、时间 | 两编号同时存在时取交集；省略时最近最多五条 |
| [after_sale_submit.py](../backend/app/services/tools/after_sale_submit.py)：`query_refund_policy` | `order_no` | `policies` 中政策 ID、名称、版本、正文和快照 | 仅服务端 policy 阶段的已核验订单；复用 `preview_request()` |
| 同文件：`submit_after_sale` | `order_no`、`reason`、`policy_id`、`policy_snapshot` | 申请号、待审核状态、`already_exists`，或受控失败 | 单订单商品行、保存确认、本轮精确确认、现行政策快照和事务复核 |
| [ticket_create.py](../backend/app/services/tools/ticket_create.py)：`create_ticket` | `issue_type`、`description` | 工单号、open 状态、类型、`already_exists` | 类型限定售后异常/投诉/人工请求；在线描述取本轮动作原话 |
| [ticket_query.py](../backend/app/services/tools/ticket_query.py)：`query_ticket` | 可选 `ticket_no` | 本人工单类型、描述、状态、创建与解决时间 | 省略编号最近最多五条；不新建工单 |

身份查询工具注入 `user_id`；退款提交还注入 `conversation_id`、`assistant_message_id`、`refund_authorized`；工单登记注入身份与两个消息定位字段。知识结果的 `sourceUrl` 对 Markdown 指向 `/api/knowledge/source/{chunkId}`，最终引用还需证据闸门和生成校验。

对话读取业务退款政策的入口是 `query_refund_policy`。`policy.py` 中的 `query_policy` 未加入静态注册表。知识 FAQ 用于解释规则，提交依据来自业务政策与快照。

## 4. 教学：只读工具如何形成调用闭环

下面仅展示消息关联，不访问模型和数据库，结果为教学常量：

```python
"""演示服务端合成工具调用及其结果关联。"""
from langchain_core.messages import AIMessage, ToolMessage

call = {"name": "query_order", "args": {}, "id": "demo-call", "type": "tool_call"}
request_message = AIMessage(content="", tool_calls=[call])
result_message = ToolMessage(
    content='{"status":"ok","found":false,"orders":[]}',
    name="query_order",
    tool_call_id="demo-call",
)
```

真实链路中调用由 `make_dispatch_tool_call()` 产生，结果由工具执行产生；仅构造消息无法证明查询发生。实际 `query_order()` 会规范化编号，在 Session 内调用 [queries.py](../backend/app/persistence/mysql/queries.py) 的 `list_user_orders()`，序列化订单和商品后关闭 Session。金额用字符串避免浮点表达，时间按 UTC 约定加 `Z`；业务结果不包含用户 ID、数据库主键和员工 ID。

订单来源与数据归属分别检查：模型提取编号先过原话/候选校验，仓储再把订单号和 `user_id` 一同放入 SQL 条件。不存在与属于他人的订单均表现为空结果，不向当前用户泄露所有者。

## 5. 意图到能力的映射

一轮识别最多四项，保留用户顺序。`SupportRequest` 的实际置信度字段为 `cofidence`；非闲聊低于 0.55 关闭业务工具，通过后继续核对来源和授权。

| 意图 | 当前处理目标与能力 |
| --- | --- |
| `order` | 查本人订单；目标不足先列真实候选 |
| `logistics` | 查物流；最近一笔或历史列表选择可先查本人订单 |
| `product` | `search_faq`，检索后核验证据与引用 |
| `refund_return` | 规则用知识检索，申请进度用 `query_after_sale`，工单进度用 `query_ticket`；办理新申请走专用退款/页面流程 |
| `after_sales` | 规则、申请、工单分别查询；明确登记处理时 `create_ticket` |
| `complaint` | 查工单或按本轮明确动作登记投诉工单 |
| `human` | 查已有工单，或明确转人工后在最终保存时进入会话人工队列 |
| `smalltalk` | 无业务工具，结合有限历史简短回答 |
| `other` | 无工具，引导补充服务目标 |

通用“查询工单/我的工单/工单进度”归 `after_sales + ticket_status`。没有工单号可直接查询最近五条，不因缺号强制澄清。它不会提交售后、登记工单或转人工。

`refund_return + create_ticket` 中的目标名是专用办理流程入口，不对应同名工单工具。`human + other` 在普通 other 回退前处理，进入人工队列无需调用 `create_ticket`。一轮最多尝试登记一项工单；某项受控失败可冻结后继续其他项，未捕获异常仍可终止图。

## 6. 退款写入：读取、确认、提交

### 6.1 先核订单和原因

[refund.py](../backend/app/agent/refund.py) 的 `_route_refund_request()` 进入订单核验。原因取本轮连续原话片段，完整保留否定、假设、程度、时间和对象限定。申请类型未知时先追问。

`_refund_order_result()` 核对本人订单。退货、换货或订单包含多个商品行时提供 `/app/service?orderNo=...&requestType=...` 页面链接，可附已核验原因；候选选择保留原申请类型。单商品退款缺原因先追问，齐备后查询政策。

### 6.2 政策匹配与固定确认

`query_refund_policy()` 复用 [service_workflow.py](../backend/app/persistence/mysql/service_workflow.py) 的 `preview_request()`，只取本人订单当前有效商家政策。

`_applicable_refund_policy()` 去空白、标点后检查原因是否为正文子串。近义表述可能漏匹配，否定、排除条件或不同对象中的文字可能误匹配，后续申请仍待审核。无覆盖依据时关闭写工具，提供核对/咨询路径并记录 `refund_policy_unavailable`；对话和页面正式提交均要求有效政策。

匹配后由生成节点附固定确认话术，正文与 `workflow_state` 同事务保存订单、原因、政策 ID 和完整快照。下一轮只从紧邻用户消息的上一条助手保存状态重建上下文。模型识别 agree 只构成语义输入。

### 6.3 提交时再次复核

派发要求 confirm 阶段和 `refund_authorized`，校验政策 ID 后从 State 取全部参数。工具按本人订单查商品行，用会话和助手消息派生稳定 `dialogue:` 幂等键；事务调用 `submit_request()`。

持久层检查订单与商品归属、订单状态、确认信息、政策当前生效及快照，并要求最近用户原文去首尾空白后精确为“确认提交”。`policy_snapshot()` 绑定 ID、key、名称、版本、正文、启用状态和生效边界；同 ID 原地更新也使旧确认失效。政策变化后清除旧政策与确认，只保留订单/原因，用户回复“重新核验”后重新读取并再次确认。

重复申请有提交键与未结束申请复核。申请创建仅处于待审核，审核通过也不代表外部支付已退款。

## 7. 工单、人工队列、消息重试

`create_user_ticket()` 核对会话和助手消息归属，以助手消息派生稳定工单号。登记只写待处理工单，不把会话改成 waiting/staff；员工处理由专用 API 完成。人工队列是独立会话状态流程，保存最终回答时提交，SSE 可发 `handoff`。

`clientMessageId` 用于用户消息对重试：完成时重放、生成中冲突、错误/中断仅满足最新轮条件时重生成。写工具另用助手消息派生业务幂等键，分别处理消息去重与副作用去重。

当前 SSE 为 `start`、`progress`、`delta`、`final`、可选 `handoff`、`done` 或 `error`。`final` 携最终正文与引用替换草稿；取消后的消息收尾和业务写入状态见 [Agent 实现详解](Agent实现详解.md)。

## 8. 按故障定位源码

| 现象 | 读取位置与检查点 |
| --- | --- |
| 工具未执行 | `route_intent` 的目标、置信度、原话、确认阶段 → 派发唯一白名单 → `run_<name>` |
| 订单/物流没有匹配 | `order_routing.py` 的来源 → `order_selection.py` 的本人候选 → `queries.py` 归属条件 |
| 知识无答案 | `search_faq` 返回状态 → 检索/精排 → `assess_knowledge` → 生成引用校验 |
| 退款旧确认被拒 | `submit_request` 的现行政策与快照；重新核验后再次确认 |
| 重发产生冲突 | `chat.py` 的 `create_message_pair`；确认是否完成、仍在生成或已有后续用户轮 |
| 服务失败 | 区分工具受控 error payload 与未捕获异常，后者可能整图 error |

工具向模型返回受控业务数据和错误消息，向量服务故障返回查询错误。数据库结构见 [数据层](数据层.md)，检索链路见 [RAG](RAG.md)，场景素材见 [测试回答](测试回答.md)。
