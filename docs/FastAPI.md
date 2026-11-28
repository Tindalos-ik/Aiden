# FastAPI：从 HTTP 入门到 Aiden 流式接口

阅读入口：[技术学习路线](技术学习路线.md)。先学习本文的路由、请求模型和依赖，再读 [LangChain](LangChain.md)、[LangGraph](LangGraph.md)、[Agent 实现详解](Agent实现详解.md)。知识检索另见 [RAG](RAG.md)。独立商品示例用于练习，项目接口在后半篇按当前源码说明。

## 1. 一次 HTTP 请求包含什么

API 是客户端与服务端约定的数据交换方式。前端发送方法、路径、参数和请求体；后端选择函数、执行业务并返回状态码和响应数据。

FastAPI 负责把 HTTP 请求映射到 Python 函数，解析参数、校验输入并序列化结果。Uvicorn 是运行 ASGI 应用的服务器，负责接收连接并将请求交给应用。

| 概念 | 含义 | 示例 |
| --- | --- | --- |
| 方法与路径 | 一起定位接口 | GET /items 与 POST /items |
| 路径参数 | 指定资源 | /items/{item_id} |
| 查询参数 | 筛选或分页 | /items?q=茶&limit=10 |
| 请求体 | 提交结构化数据 | JSON 商品名称与价格 |
| 响应 | 状态码、响应头、正文 | 201 与新建商品 JSON |

常见方法：GET 读取、POST 新建或触发操作、PUT 整体替换、PATCH 局部修改、DELETE 删除。实际行为由路由定义。

常见状态码：200 成功，201 新建成功，202 已接受后台任务，204 无响应正文，400 业务输入不符，401 未登录，403 角色/权限不足，404 资源不存在，409 状态冲突，422 输入校验失败，500 未处理服务错误。

## 2. 独立练习：商品 API

练习把商品保存在进程字典，重启后清空。它用于观察方法、路径、Pydantic 和响应模型，不接入 Aiden 数据库。

### 2.1 准备环境

在一个单独练习目录中执行：

```powershell
uv init --bare --offline --no-python-downloads
uv add --offline --no-python-downloads "fastapi[standard]"
```

练习需要本机已有 Python 3.10+ 和 FastAPI 所用的缓存。Aiden 自身依赖由 [后端 uv 项目](../backend/pyproject.toml) 声明，包括 `fastapi>=0.115,<1.0`、`uvicorn[standard]>=0.30,<1.0`。

### 2.2 保存 main.py

```python
"""通过内存商品数据演示 FastAPI 路由和请求校验。"""
from typing import Annotated
from fastapi import FastAPI, HTTPException, Query, status
from pydantic import BaseModel, Field

app = FastAPI(title="商品 API")

class ItemCreate(BaseModel):
    """定义客户端提交的商品名称、正价格和可选说明。"""
    name: str = Field(min_length=1, max_length=50)
    price: float = Field(gt=0)
    description: str | None = None

class ItemOut(BaseModel):
    """定义响应中的商品编号和公开字段。"""
    id: int
    name: str
    price: float
    description: str | None = None

items: dict[int, ItemOut] = {}
next_id = 1

@app.get("/items", response_model=list[ItemOut])
def list_items(
    q: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> list[ItemOut]:
    """按可选 q 筛选名称，并按 limit 限制返回条数。"""
    result = list(items.values())
    if q:
        result = [item for item in result if q.casefold() in item.name.casefold()]
    return result[:limit]

@app.post("/items", response_model=ItemOut, status_code=status.HTTP_201_CREATED)
def create_item(body: ItemCreate) -> ItemOut:
    """用 body 中的商品字段创建记录并分配编号。"""
    global next_id
    item = ItemOut(id=next_id, **body.model_dump())
    items[next_id] = item
    next_id += 1
    return item

@app.get("/items/{item_id}", response_model=ItemOut)
def read_item(item_id: int) -> ItemOut:
    """读取 item_id 对应商品，缺失时返回 404。"""
    item = items.get(item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="找不到这件商品")
    return item
```

### 2.3 启动与操作

在练习目录执行：

```powershell
uv run --offline --no-python-downloads --locked fastapi dev main.py
```

打开终端显示地址的 `/docs`，展开 POST /items，选择 Try it out，提交：

```json
{"name":"乌龙茶","price":12.5,"description":"清香型"}
```

接口按代码返回 201 与带 id 的商品。再用 GET /items 列表，或 GET /items/{item_id} 读取该编号。把 price 改为负数、name 留空、limit 设为 101，可观察 422；查询不存在的整数编号可观察 404。在服务器终端按 Ctrl+C 停止。以上是操作指南，未附运行结果。

### 2.4 逐段理解

1. `app = FastAPI()` 创建应用。Uvicorn 用 `main:app` 表示模块 main 中的 app 对象。
2. `@app.get()` 和 `@app.post()` 将方法/路径注册到函数。
3. `{item_id}` 对应路径参数；类型 int 让框架解析整数并生成接口说明。
4. q 与 limit 是简单类型且不在路径中，因此作为查询参数；默认值让它们可省略。
5. `ItemCreate` 继承 BaseModel，声明 JSON 请求体形状；Field 限制长度和范围。
6. `response_model` 声明输出格式，参与响应校验、字段过滤与 OpenAPI 文档生成。
7. `raise HTTPException()` 结束当前请求并返回指定错误；异常应抛出。

阅读接口可依次问：方法和路径是什么，参数来自哪里，输入怎样校验，谁执行业务，成功/失败返回什么。

## 3. 关键机制在项目中的对应

### 参数与校验

路径同名变量来自 URL；简单类型通常为查询参数；Pydantic 模型通常来自 JSON body；Cookie/Header 可显式声明。类型标注同时服务代码阅读、解析校验和 OpenAPI。

格式、必填、长度和枚举由 FastAPI/Pydantic 处理；会话归属、当前状态和政策适用等由业务代码处理。[schemas.py](../backend/app/api/schemas.py) 当前定义：

| 模型 | 字段 |
| --- | --- |
| `LoginRequest` | account、password 各 1 至 255；role 为 user/staff，默认 user |
| `CreateConversationRequest` | 当前请求体为空对象 |
| `StreamMessageRequest` | text 1 至 4000；可选 clientMessageId 1 至 100 |
| `HumanMessageRequest` | text 1 至 4000 |
| `MessageFeedbackRequest` | rating 为 satisfied/unsatisfied |

消息路由另对 text 去首尾空白，空正文返回 422。

### 同步与异步

普通 `def` 可执行同步仓储逻辑；`async def` 可 await 异步模型并消费事件流。项目普通读取/写入路由多用同步函数，`stream_message()` 用异步函数。数据库连接只在短操作内持有，模型等待期间不保留 Session。

### Depends 与 APIRouter

`Depends(current_actor)` 先执行身份依赖，成功后把返回值传入 actor。依赖抛出 HTTPException 时直接结束请求。多个路由可复用同一身份步骤。

`APIRouter(prefix="/api/auth")` 组织一组接口，再由主应用 `include_router()` 注册；组内 `/login` 拼成 `/api/auth/login`。路由组既能逐接口声明依赖，也能通过 router 的 dependencies 统一要求员工身份。

## 4. Aiden 的 HTTP 入口

```mermaid
graph TD
    Browser["浏览器"] --> Remote["remote.ts fetch"]
    Remote --> Proxy["开发代理 /api"]
    Proxy --> App["FastAPI app"]
    App --> Auth["Cookie 和角色依赖"]
    Auth --> Route["业务路由"]
    Route --> Store["MySQL 仓储"]
    Route --> Graph["LangGraph"]
    Store --> Json["JSON 响应"]
    Graph --> Sse["SSE 响应"]
    Json --> Browser
    Sse --> Browser
```

[remote.ts](../frontend/src/api/remote.ts) 使用 fetch，带 `credentials: 'include'`；本地 Vite 代理把 `/api` 请求转给后端。应用入口 [main.py](../backend/app/main.py) 注册认证、会话、知识来源、RAG、员工接待、主题分类、可观测性和用户/员工售后路由。模块导入只注册应用，最终表结构由 `models.py` 的 `Base.metadata` 定义，须显式初始化缺失表。

| 模块 | 类/函数与职责 |
| --- | --- |
| [main.py](../backend/app/main.py) | app、include_router、health；注册接口与进程健康检查 |
| [auth.py](../backend/app/api/routes/auth.py) | login/me/logout；签发、恢复与撤销登录会话 |
| [deps.py](../backend/app/api/deps.py) | current_identity/current_actor/current_staff；Cookie 和角色 |
| [conversations.py](../backend/app/api/routes/conversations.py) | stream_message、messages、handoff；消息、流和人工入口 |
| [chat.py](../backend/app/persistence/mysql/chat.py) | 会话与消息归属、消息对、历史、终态写入 |
| [graph.py](../backend/app/agent/graph.py) | build_support_graph；语义、工具、证据和回答编排 |
| [sse.py](../backend/app/api/sse.py) | sse_event/progress_payload；编码与受控事件筛选 |

## 5. 登录、角色与资源归属

`POST /api/auth/login` 通过 `verify_user()` 验证 account/password/role，成功后 `create_session()` 创建随机令牌，数据库保存令牌哈希和过期时间。响应设置 HttpOnly、SameSite=lax、Path=/ 的 Cookie；Secure 由 `SESSION_COOKIE_SECURE` 控制，名称由 `SESSION_COOKIE_NAME` 配置，默认有效期由 `SESSION_TTL_SECONDS` 控制。

`GET /api/auth/me` 经 `current_identity()` 恢复用户或员工身份；`POST /api/auth/logout` 撤销服务端会话并清 Cookie，返回 204。

依赖分为三层：

1. `current_identity()`：Cookie 对应有效登录记录，否则 401。
2. `current_actor()` / `current_staff()`：分别限制普通用户/员工，不符返回 403。
3. 路由和仓储：使用可信 actor.id 检查会话、订单、消息等具体资源归属；他人会话与不存在的会话均返回 404。

HttpOnly 约束脚本读取 Cookie；业务访问范围由后两层检查决定。

## 6. 主要路由与结果

| 方法和路径 | 结果及关键行为 |
| --- | --- |
| GET /api/health | `{"status":"ok"}`，检查 API 进程存活 |
| POST /api/auth/login；GET /me；POST /logout | 登录、恢复、退出 |
| GET /api/conversations | 当前用户会话列表 |
| POST /api/conversations | body 为 {}，创建会话，201 |
| GET /api/conversations/{id}/messages | 当前用户会话历史 |
| POST /api/conversations/{id}/messages/stream | text 与可选 clientMessageId，返回 SSE |
| POST /api/conversations/{id}/handoff | 申请人工队列 |
| POST /api/conversations/{id}/messages | waiting/staff 阶段写用户留言，不触发图 |
| POST /api/conversations/{id}/messages/{messageId}/feedback | 评价本人已完成助手回答 |
| GET /api/knowledge/source/{chunkId} | 登录普通用户读取允许知识目录中的 Markdown 来源 |
| /api/staff/queue 与 /api/staff/conversations/* | 员工查询队列、接单、读取/发送消息、关闭会话 |
| /api/service/* 与 /api/staff/service/* | 用户申请/预览/工单，以及员工售后处理 |
| /api/rag/* | 员工建库、审核问题池、任务和评估控制台 |
| /api/topics/* | 员工主题分类任务、结果、统计和报告 |
| /api/observability/* | 员工观测状态、概览、trace 列表/详情 |

表中 /me、/logout 沿用同一 auth 前缀；控制台按路由组导航，具体请求字段以对应源码和 `/docs` 为准。

RAG 的 overview/preview/chunks/mining/jobs 等 GET 接口查看状态；preview 不写库；milvus 查看实际集合及分页标量字段。POST jobs/{kind} 接受后台任务并返回 202；本地向量服务管理限定当前 API 进程拥有的子进程。详见 [RAG](RAG.md) 与 [Milvus](Milvus.md)。

售后页面先 GET `/api/service/orders/{order_no}/after-sale-preview` 获取当前政策，再 POST `/api/service/after-sales` 携带 policySnapshot 等确认参数；提交时重新复核政策。工单处理与人工会话接待分别实现。退款申请和审核尚未接通外部支付到账流程，见 [售后与工单](售后与工单.md)。

## 7. 一条聊天消息的生命周期

### 写入消息对

`stream_message()` 先核会话归属与输入，再调用 `create_message_pair()`。仓储锁会话行，在同一事务插入用户原文和助手 streaming 占位。

同一 clientMessageId 必须绑定相同原文：完成记录重放，生成中拒绝并发；错误/中断记录只在仍属最新用户轮、会话为 bot 且无其他生成时重用该用户消息并重生成。会话已进入 waiting/staff 后走普通人工消息入口。

### 消费图事件

路由给图传入认证身份、会话 ID 和助手消息 ID，以 `astream_events(version="v2")` 消费。图加载有限历史、拆分并处理有序诉求、核验证据、生成并保存。路由过滤事件后编码为 SSE：

| 事件 | 载荷 | 客户端用途 |
| --- | --- | --- |
| start | messageId | 确定助手消息记录 |
| progress | stage、message | 展示受控阶段和工具进度 |
| delta | text | 追加生成中的未核验草稿 |
| final | text、citations | 替换草稿并设置最终引用 |
| handoff | {} | 已提交人工队列转换 |
| done | {} | 正常结束 |
| error | error | 错误结束，与 done 互斥 |

只转发 generate 内的 `support_answer_delta`；识别 JSON、模型推理和工具原始结果不直接透传。`save_answer` 的 `on_chain_end` 触发 final，完成重放只发 start/final/done。后端没有独立 citations 事件。

生成引用核验可能替换草稿，final 对应已保存正文。`finish_assistant_message()` 同事务保存正文、引用、检索快照、低置信度记录、退款阶段及必要人工状态。

## 8. SSE 编码、错误和取消

`sse_event()` 输出事件名、JSON data 与末尾空行，下面为协议样例：

```text
event: start
data: {"messageId":"示例助手ID"}

event: delta
data: {"text":"生成中的草稿"}

event: final
data: {"text":"已保存正文","citations":[]}

event: done
data: {}

```

网络读取块和事件边界独立：一次读取可能只有半行，也可能有多个事件。[remote.ts](../frontend/src/api/remote.ts) 的 `readSseStream()` 缓存未完成行、处理事件边界。该聊天入口使用带 JSON body 的 POST fetch 流；EventSource 常见的 GET 接法不能直接替代它。

流开始前，身份、输入、归属和消息冲突返回 HTTP 401/403/404/409/422。StreamingResponse 开始后，配置或执行失败通过 error 事件报告，并收尾助手状态。客户端先检查 HTTP 状态，再处理流内终止事件。

浏览器 AbortController 取消后，服务端传播 CancelledError 并在 finally 收尾。尚未取得保存结果时以空正文 stopped 结束，草稿不落库；仓储只更新 streaming 行，保护已提交 complete，避免迟到取消覆盖结果。此前工具已提交的业务写入继续存在；供应商是否立即停止生成/计费取决于其取消行为。

## 9. 启动项目与查看接口

根目录 [start.ps1](../start.ps1) 检查本地配置，准备 MySQL、模型表与演示用户，再启动 API 和前端。模型表初始化读取 `backend/.env`，仅补建当前数据库中的缺失表，不清空数据、不自动修改已有列。Milvus 需要独立部署；配置见 [数据库](数据库.md)、[Milvus](Milvus.md)。手动启动后端时，先在 backend 目录初始化模型表，再启动 API：

```powershell
uv run --no-sync python -m scripts.init_database
uv run --no-sync python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

该命令与启动脚本默认均不开热重载。控制台后台任务和内存进度属于 API worker；reload 重启会中断任务，并触发清理该进程拥有的本地向量子进程。进行长任务时，待任务结束再手动重启。

访问 `http://127.0.0.1:8000/docs` 查看当前接口；健康端点仅检查进程，数据库、登录、模型和检索依赖按各自操作检查。员工接待当前采用 HTTP 和页面刷新。

## 10. 按请求顺序排查

1. HTTP 401/403：查 Cookie 是否带上、服务端会话是否有效、角色依赖是否匹配。
2. HTTP 404：查路径和资源归属；HTTP 409 查会话状态、生成冲突和幂等键。
3. HTTP 422：查 schema 的类型/长度与路由空白校验。
4. 有 start 无正文：查模型配置与 progress/error，按图节点定位识别、工具或生成阶段。
5. 有 delta 无 final：查引用校验、保存事务、网络取消及消息终态。
6. final 后显示重复正文：查前端是否替换草稿；SSE 分块异常查 readSseStream 缓冲逻辑。

## 官方资料

- [Tutorial](https://fastapi.tiangolo.com/tutorial/) 与 [First Steps](https://fastapi.tiangolo.com/tutorial/first-steps/)：应用、开发服务器和自动文档。
- [Path Parameters](https://fastapi.tiangolo.com/tutorial/path-params/)、[Query Parameters](https://fastapi.tiangolo.com/tutorial/query-params/)：参数解析。
- [Request Body](https://fastapi.tiangolo.com/tutorial/body/)、[Response Model](https://fastapi.tiangolo.com/tutorial/response-model/)：输入输出模型。
- [Handling Errors](https://fastapi.tiangolo.com/tutorial/handling-errors/)、[Dependencies](https://fastapi.tiangolo.com/tutorial/dependencies/)：错误和复用依赖。
- [Bigger Applications](https://fastapi.tiangolo.com/tutorial/bigger-applications/)：路由拆分。
- [Concurrency and async / await](https://fastapi.tiangolo.com/async/)：同步与异步。
- [Server-Sent Events](https://fastapi.tiangolo.com/tutorial/server-sent-events/)：SSE 概念及框架支持；项目具体编码见 sse.py。
