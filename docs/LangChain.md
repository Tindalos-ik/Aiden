# LangChain：消息、模型接口与工具调用

阅读顺序：[技术学习路线](技术学习路线.md) → 本文 → [LangGraph](LangGraph.md) → [Agent 实现详解](Agent实现详解.md)。HTTP 和流式传输见 [FastAPI](FastAPI.md)，知识处理见 [RAG](RAG.md)。文中的独立示例用于理解接口，项目调用以对应源码为准。

## 1. LangChain 在调用链中的位置

LLM 接受消息并返回消息，数据库工具接受业务参数并返回事实。LangChain 提供统一的模型接口、消息类型、Runnable 和工具描述，让这些组件能够组合。Aiden 用它调用模型、表达工具调用与结果，并通过 LangGraph 编排业务流程。

[后端 uv 项目](../backend/pyproject.toml) 声明 `langchain>=1.0,<2.0`、`langchain-openai>=0.2.10,<2.0`；`langchain-core` 也单独声明，供源码中的 `langchain_core` 导入使用。声明范围用于依赖解析，实际安装版本由本地环境决定。

## 2. Messages：保留角色与调用关系

| 类型 | 内容 | Aiden 用法 |
| --- | --- | --- |
| `SystemMessage` | 行为约束、当前阶段指令 | 客服约束、识别 schema、证据评估要求 |
| `HumanMessage` | 用户输入 | 当前原话、有限历史、单项问题与证据输入 |
| `AIMessage` | 助手正文或工具调用 | 模型回答、服务端合成调用 |
| `ToolMessage` | 一次工具执行的结果 | 订单事实、知识结果、提交状态 |

单独的字符串容易丢失“谁说的、属于哪个调用”。消息类型保留这些结构。工具结果通过 `tool_call_id` 关联调用；这个 ID 用于匹配消息，身份另外从认证状态传递。

下面仅构造内存消息：

```python
"""展示工具调用消息与结果消息的配对。"""
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

messages = [HumanMessage(content="查询订单")]
call = {"name": "lookup_demo", "args": {}, "id": "demo-1", "type": "tool_call"}
messages.append(AIMessage(content="", tool_calls=[call]))
messages.append(ToolMessage(
    content='{"status":"ok"}', name="lookup_demo", tool_call_id="demo-1",
))
```

Aiden 的调用记录由 [nodes/tools.py](../backend/app/agent/nodes/tools.py) 的 `make_dispatch_tool_call()` 在服务端创建，工具节点执行后补上结果消息。阅读 `AIMessage` 时要结合创建位置区分模型输出与服务端构造。

## 3. Runnable：组件的调用方式

Runnable 是接受输入并产生输出的组件，模型客户端是其中一种。常用接口：

| 方法 | 作用 | 何时得到结果 |
| --- | --- | --- |
| `invoke` | 同步执行 | 完整输出完成后 |
| `ainvoke` | 异步执行 | await 等到完整输出 |
| `stream` / `astream` | 同步/异步消费片段 | 执行过程中逐片段得到 |
| `bind` | 绑定调用参数，返回新组件 | 此时尚未发请求 |
| `with_config` | 绑定 callbacks、metadata 等执行配置 | 随后调用时生效 |

`ainvoke` 适合后续步骤需要完整 JSON 的识别阶段；`astream` 适合生成过程中展示文本。异步描述等待方式，流式描述结果交付方式。同步数据库库的调用也不会因为放进 async 函数就自动成为异步 I/O。

Aiden 的 [models.py](../backend/app/agent/models.py) `create_models()` 创建两套客户端：

- **答复模型：** `ChatOpenAI`，温度 0.2，`streaming=True`，`max_tokens=800`。
- **JSON 模型：** 同一配置创建另一客户端，关闭 streaming 和 stream_usage，再绑定 `response_format={"type":"json_object"}`。

请求发生在节点的 `ainvoke()` 或 `astream()`。模型名、密钥、兼容地址来自 [settings.py](../backend/app/config/settings.py)。`OPENAI_BASE_URL` 配置兼容服务；思考模式和 usage 参数按服务支持情况设置。源码注释说明：某些思考服务要求工具历史携带 `reasoning_content`，项目合成调用没有该字段，可用 `OPENAI_THINKING_MODE=disabled` 处理这种兼容情形。模型凭据只在本地配置，示例使用占位值。

## 4. JSON 模式与 Pydantic 分别做什么

JSON mode 引导服务返回 JSON 对象；Pydantic 检查字段、类型、长度、枚举和值域。业务路由再核对来源和权限。项目调用顺序是：

```mermaid
graph LR
    Schema["Pydantic JSON Schema"] --> Prompt["阶段指令和当前消息"]
    Prompt --> Model["json_model.ainvoke"]
    Model --> Parse["SupportRequests.model_validate_json"]
    Parse --> Route["服务端语义路由和授权"]
```

[节点实现](../backend/app/agent/nodes/intent.py) 的 `_structured_messages()` 移除历史 SystemMessage，加入本阶段指令和 schema；`make_recognize_intent()` 使用 [intent.py](../backend/app/agent/intent.py) 的 `SupportRequests`。

识别先仅看本轮原话，格式异常再试一次。历史超过两条消息且存在退款上下文、上轮规范订单列表，或某项为 other/需澄清时，带历史再识别。多项必须附属于本轮的 `original_question_quote`；最多四项，超出要求分批。当前入口使用 JSON mode 加显式校验，`with_structured_output()` 可留作框架扩展学习。

以下例子只在本地解析 JSON，字段沿用项目实际拼写 `cofidence`：

```python
"""演示固定枚举和浮点范围的本地结构校验。"""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class IntentDemo(BaseModel):
    """只保留演示所需的类别与分数。"""
    model_config = ConfigDict(extra="forbid")
    intent: Literal["order", "other"]
    cofidence: float = Field(ge=0, le=1, strict=True)

parsed = IntentDemo.model_validate_json('{"intent":"order","cofidence":0.8}')
```

完整契约还包含目标、订单引用、申请/工单编号、动作原话、退款原因、申请类型、确认态度和澄清字段，详见 [语义识别与意图路由前置层](语义识别与意图路由前置层.md)。

## 5. Tool：从函数签名到执行能力

`@tool` 根据函数名、类型标注和说明生成工具对象。下面示例只计算两个整数：

```python
"""演示 LangChain 工具封装和本地调用。"""
from langchain_core.tools import tool

@tool
def add_demo(left: int, right: int) -> int:
    """返回 left 与 right 两个整数参数之和。"""
    return left + right

result = add_demo.invoke({"left": 2, "right": 3})
```

业务工具增加了数据库归属和事务要求。项目在 [registry.py](../backend/app/services/tools/registry.py) 静态登记 `query_order`、`query_logistics`、`search_faq`、`query_after_sale`、`query_refund_policy`、`submit_after_sale`、`create_ticket`、`query_ticket`。

实际执行由三层组成：

1. `route_intent()` 根据固定意图/目标、原话及业务事实设置本项白名单。
2. `make_dispatch_tool_call()` 要求唯一合法工具，并从已核验 State 构造业务参数。
3. `ToolNode` 执行，`InjectedState` 注入用户身份等可信字段，仓储按本人归属查询或复核写入。

例如 [customer.py](../backend/app/services/tools/customer.py) 的 `query_order()` 从图中注入 `user_id`，在短 Session 内查询本人订单并序列化；模型只理解业务问题。单商品退款还要求现行商家政策、跨轮固定确认与提交事务复核，见 [tools](tools.md)。

Aiden 当前采用服务端固定流程，不使用自主 ReAct 选工具或动态 MCP。框架工具描述、工具执行器、业务权限可分别阅读，便于理解哪一层做了什么。

## 6. 模型片段如何到达浏览器

[answer.py](../backend/app/agent/nodes/answer.py) 的 `make_generate()` 按冻结的单项结果生成：

1. `model.astream()` 逐片段返回消息。
2. `_display_text()` 提取字符串或 `text/output_text` 正文块，过滤其他块类型。
3. 节点通过 `adispatch_custom_event()` 发布 `support_answer_delta`。
4. FastAPI 只转发来自 generate 节点的该自定义事件为 SSE delta。
5. 节点完成引用校验，保存最终正文后，路由发送 final 与 done。

识别和证据评估也会调用模型，但其内容不直接逐字转发。`delta` 是未核验草稿；最终正文可能因缺失/越界引用替换为拒答。`final` 携 `text`、`citations`，前端用它替换草稿。引用编号检查验证来源集合，逐事实语义仍由证据评估与生成质量决定。

取消 HTTP 请求会影响流消费和图收尾；已提交业务写入不随之回滚，供应商停止生成/计费由其接口行为决定。完整事件与数据库终态见 [FastAPI](FastAPI.md)。

## 7. 把一次项目调用串起来

| 步骤 | 源码 | 观察结果 |
| --- | --- | --- |
| 接收用户消息 | [conversations.py](../backend/app/api/routes/conversations.py)：`stream_message` | 可信身份、消息对、start |
| 加载有限历史 | [context.py](../backend/app/agent/nodes/context.py)：`make_load_context` | LangChain 消息、退款上下文 |
| 结构化识别 | [nodes/intent.py](../backend/app/agent/nodes/intent.py)：`make_recognize_intent` | 有序 requests |
| 授权和合成调用 | 同文件 `route_intent` → [nodes/tools.py](../backend/app/agent/nodes/tools.py) | 唯一工具调用 |
| 执行与冻结 | [graph.py](../backend/app/agent/graph.py)、[request.py](../backend/app/agent/nodes/request.py) | ToolMessage、request_results |
| 生成与保存 | [answer.py](../backend/app/agent/nodes/answer.py) → [context.py](../backend/app/agent/nodes/context.py) | 草稿、最终正文、引用与 final |

## 8. 阅读错误时分清层级

- **模型客户端构造正常，请求失败：** 查必需配置、模型名、兼容服务参数、网络与认证。
- **JSON 合法，未执行工具：** 查 Pydantic 约束、`cofidence`、目标组合、原话与确认阶段。
- **知识工具失败：** 查 embedding、Milvus、rerank；项目对检索故障返回错误，未静默转 MySQL LIKE。
- **受控错误与异常：** 工具返回 error payload 可收尾当前项；单工具节点设置 `handle_tool_errors=False`，未捕获异常继续向路由传播。
- **回调记录：** `with_config` 的 callbacks/metadata 用于执行观测；模型调用信息和业务结果可分别查看。

继续学习 Runnable 组合和框架自主 Agent 时，可对照项目固定编排阅读：[LangChain 概览](https://docs.langchain.com/oss/python/langchain/overview)、[消息](https://docs.langchain.com/oss/python/langchain/messages)、[工具](https://docs.langchain.com/oss/python/langchain/tools)。
