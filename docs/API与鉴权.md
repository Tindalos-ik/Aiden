# API 与鉴权

后端基于 FastAPI 构建，入口位于 [main.py](../backend/app/main.py)。模块导入阶段只注册路由与关闭钩子，不连接数据库或自动建表。关闭钩子 `shutdown_owned_embedding()` 在进程退出时调用 `stop_owned_embedding_on_shutdown()`，仅清理当前 API 进程拉起的本地 Embedding 子进程。

## 全局配置

配置由 [settings.py](../backend/app/config/settings.py) 集中加载 `backend/.env`：

| 配置组 | 环境变量 / 属性 | 默认值与规则 |
| --- | --- | --- |
| 模型调用 | `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL`、`OPENAI_THINKING_MODE` | `OPENAI_THINKING_MODE` 仅允许 `enabled`、`disabled` 或留空，非法值直接抛 `ValueError` |
| Cookie 会话 | `SESSION_COOKIE_NAME`、`SESSION_COOKIE_SECURE`、`SESSION_TTL_SECONDS` | 默认 Cookie 名 `aiden_session`，`secure=False`，有效期 7 天（`604800` 秒） |
| 上下文裁剪 | `max_history_messages`、`max_message_chars`、`max_context_chars` | 硬上限：最近 16 条消息、单条 2000 字、总上下文 12000 字 |
| 可观测性 | `LANGFUSE_PUBLIC_KEY`、`LANGFUSE_SECRET_KEY`、`LANGFUSE_BASE_URL` | 三项同时非空时 `langfuse_enabled` 为真 |

## Cookie 鉴权与角色依赖

认证与会话逻辑分布在 [auth.py](../backend/app/api/routes/auth.py)、[deps.py](../backend/app/api/deps.py) 和 [chat.py](../backend/app/persistence/mysql/chat.py)：

```mermaid
sequenceDiagram
    participant C as 浏览器
    participant Auth as auth.py
    participant DB as MySQL (users / login_sessions)
    participant Deps as deps.py

    C->>Auth: POST /api/auth/login (account, password, role)
    Auth->>DB: 查询用户盐值与摘要后关闭 Session
    Auth->>Auth: 事务外执行 PBKDF2-SHA256 (180,000 轮) 校验密码
    Auth->>DB: 清理过期会话，写入 sha256(token) 至 login_sessions
    Auth-->>C: Set-Cookie (HttpOnly, SameSite=Lax)
    C->>Deps: 后续请求携带 Cookie
    Deps->>DB: 按 token_hash 且 expires_at > now 查 User
    Deps-->>Deps: current_identity -> current_actor(user) / current_staff(staff)
```

- **凭据存储安全**：密码采用 16 字节随机盐 + 180,000 轮 PBKDF2-SHA256 校验，且密码校验放在关闭数据库 Session 之后执行，避免占满连接池；登录令牌由 `secrets.token_urlsafe(32)` 生成，数据库仅存其 SHA-256 摘要。
- **三级认证依赖（[deps.py](../backend/app/api/deps.py)）**：
  - `current_identity`：解析 Cookie 并返回 `{"id", "name", "role", "email"}`，缺失或过期返回 `401`。
  - `current_actor`：基于 `current_identity`，要求 `role == "user"`，否则返回 `403`。
  - `current_staff`：基于 `current_identity`，要求 `role == "staff"`，否则返回 `403`。
- **数据隔离**：普通用户接口全部在 SQL `WHERE` 子句中使用 `actor["id"]` 过滤归属，他人会话或订单统一按不存在处理。

## 全部 HTTP 路由总览

### 存活与认证

| 方法与路径 | 路由文件 | 认证角色 | 核心功能 |
| --- | --- | --- | --- |
| `GET /api/health` | [main.py](../backend/app/main.py) | 无 | 进程存活检查，返回 `{"status": "ok"}` |
| `POST /api/auth/login` | [auth.py](../backend/app/api/routes/auth.py) | 无 | 校验账号、密码与角色，写入 `login_sessions` 并下发 Cookie |
| `GET /api/auth/me` | [auth.py](../backend/app/api/routes/auth.py) | `user` / `staff` | 返回当前登录身份资料 |
| `POST /api/auth/logout` | [auth.py](../backend/app/api/routes/auth.py) | Cookie 可选 | 删除服务端会话记录并清除 Cookie，返回 `204` |

### 客户会话与知识原文

| 方法与路径 | 路由文件 | 认证角色 | 核心功能 |
| --- | --- | --- | --- |
| `GET /api/conversations` | [conversations.py](../backend/app/api/routes/conversations.py) | `user` | 列出本人全部会话 |
| `POST /api/conversations` | [conversations.py](../backend/app/api/routes/conversations.py) | `user` | 新建 `bot` 状态会话，返回 `201` |
| `GET /api/conversations/{id}/messages` | [conversations.py](../backend/app/api/routes/conversations.py) | `user` | 获取本人指定会话历史消息 |
| `POST /api/conversations/{id}/messages/stream` | [conversations.py](../backend/app/api/routes/conversations.py) | `user` | 原子写入消息对并开启 Agent SSE 流式回复 |
| `POST /api/conversations/{id}/messages` | [conversations.py](../backend/app/api/routes/conversations.py) | `user` | 人工 `waiting`/`staff` 阶段普通留言 |
| `POST /api/conversations/{id}/handoff` | [conversations.py](../backend/app/api/routes/conversations.py) | `user` | 主动转入站内人工队列 |
| `POST /api/conversations/{id}/messages/{msg_id}/feedback` | [conversations.py](../backend/app/api/routes/conversations.py) | `user` | 对已完成助手消息提交 `satisfied`/`unsatisfied` 评价；负反馈自动抄送低置信度问题池 |
| `GET /api/knowledge/source/{chunk_id}` | [knowledge_sources.py](../backend/app/api/routes/knowledge_sources.py) | `user` | 按已向量化块的 `source_path` 返回知识目录内 `.md` UTF-8 原文，含路径越界校验 |

### 售后、工单与站内人工

| 方法与路径 | 路由文件 | 认证角色 | 核心功能 |
| --- | --- | --- | --- |
| `GET /api/service/orders` | [service_workflow.py](../backend/app/api/routes/service_workflow.py) | `user` | 本人最近至多 100 笔订单与商品摘要 |
| `GET /api/service/orders/{order_no}/after-sale-preview` | [service_workflow.py](../backend/app/api/routes/service_workflow.py) | `user` | 预览本人订单适用政策与快照摘要 |
| `POST /api/service/after-sales` | [service_workflow.py](../backend/app/api/routes/service_workflow.py) | `user` | 提交售后申请（需政策快照 SHA-256 与 `submissionKey`），返回 `201` |
| `GET /api/service/after-sales` | [service_workflow.py](../backend/app/api/routes/service_workflow.py) | `user` | 本人最近至多 100 条售后申请 |
| `POST /api/service/after-sales/{id}/cancel` | [service_workflow.py](../backend/app/api/routes/service_workflow.py) | `user` | 取消本人未处理完成的售后申请 |
| `GET /api/service/tickets` | [service_workflow.py](../backend/app/api/routes/service_workflow.py) | `user` | 本人最近至多 100 条工单 |
| `GET /api/staff/service/after-sales` | [service_workflow.py](../backend/app/api/routes/service_workflow.py) | `staff` | 最近至多 200 条售后申请（附带商品名与政策依据） |
| `POST /api/staff/service/after-sales/{id}/transition` | [service_workflow.py](../backend/app/api/routes/service_workflow.py) | `staff` | 员工流转售后申请状态 |
| `GET /api/staff/service/tickets` | [service_workflow.py](../backend/app/api/routes/service_workflow.py) | `staff` | 最近至多 200 条工单 |
| `POST /api/staff/service/tickets/{id}/transition` | [service_workflow.py](../backend/app/api/routes/service_workflow.py) | `staff` | 员工流转工单状态并可关联售后申请 |
| `GET /api/staff/queue` | [staff.py](../backend/app/api/routes/staff.py) | `staff` | 查询待接入与本人负责的会话队列 |
| `GET /api/staff/conversations/{id}/messages` | [staff.py](../backend/app/api/routes/staff.py) | `staff` | 查看待接入或本人负责会话的历史消息 |
| `POST /api/staff/conversations/{id}/accept` | [staff.py](../backend/app/api/routes/staff.py) | `staff` | 员工接入 `waiting` 会话 |
| `POST /api/staff/conversations/{id}/messages` | [staff.py](../backend/app/api/routes/staff.py) | `staff` | 员工发送人工回复 |
| `POST /api/staff/conversations/{id}/close` | [staff.py](../backend/app/api/routes/staff.py) | `staff` | 员工结束 `staff` 会话 |

### 员工运营（RAG、主题分类与观测）

以下接口组均在路由级强制绑定 `Depends(current_staff)`：

- **RAG 管理与审核（[rag_admin.py](../backend/app/api/routes/rag_admin.py)，前缀 `/api/rag`）**：
  - 概览与数据浏览：`GET /overview`、`/milvus`、`/preview`、`/chunks`、`/mining`、`/jobs`
  - 后台任务与本地向量进程：`POST /jobs/{kind}`（返回 `202`，并发冲突返回 `409`）、`POST /jobs/{job_id}/stop`、`POST /embedding/start`、`POST /embedding/stop`
  - 评估结果与断点：`GET /evals/customer-rag-v1`、`GET /evals/customer-workflow-v2`、`GET /evals/checkpoints`（均带 `Cache-Control: no-store`）
  - 低置信度审核队列：`GET /review-queue`、`GET /review-queue/{id}`、`POST /review-queue/{id}/approve`、`POST /review-queue/{id}/reject`、`POST /review-queue/{id}/retry-ingestion`
- **主题分类（[topics.py](../backend/app/api/routes/topics.py)，前缀 `/api/topics`）**：
  - `GET /availability`、`GET /jobs`、`GET /jobs/{id}`、`POST /jobs/batch`、`POST /jobs/evaluation`、`GET /results`、`GET /results/{source_id}`、`GET /stats`、`GET /reports`、`GET /reports/{id}`
- **观测与用量（[observability.py](../backend/app/api/routes/observability.py)，前缀 `/api/observability`）**：
  - `GET /status`、`GET /overview`、`GET /traces`、`GET /traces/{trace_id}`

## 流式消息生命周期与幂等事务

核心实现在 [conversations.py](../backend/app/api/routes/conversations.py) 的 `stream_message()` 与 [chat.py](../backend/app/persistence/mysql/chat.py) 的 `create_message_pair()`。

### 1. 建流前的原子消息对与幂等重发

调用 `POST /api/conversations/{id}/messages/stream` 时，请求体 [schemas.py](../backend/app/api/schemas.py) 校验 `text`（1–4000 字符）和可选 `clientMessageId`（1–100 字符）。`create_message_pair()` 在单个短事务内对 `Conversation` 行加 `SELECT ... FOR UPDATE` 锁：

- **首次发送**：校验会话归属、状态必须为 `bot` 且不存在进行中的 `streaming` 助手消息；随后同事务插入 `user(status="complete")` 与 `assistant(status="streaming")`，两者共用 `client_message_id`（创建时间相差 1 微秒以保证排序）。事务提交并释放连接后，才返回 `StreamingResponse`。
- **同键重发（提供 `clientMessageId` 且已存在同会话用户消息）**：
  - 原文不一致：返回 `409 Conflict`。
  - 对应助手消息已是 `complete`：返回 `should_generate=False`，路由直接按 SSE 顺序重放已落库的 `start -> final -> done`。
  - 对应助手消息仍是 `streaming`：返回 `409 Conflict`。
  - 对应助手消息为 `error` 或 `stopped`：确认该轮仍是会话最新用户消息且会话保持 `bot` 状态后，原地重置助手行为 `streaming` 并清空旧字段，重新进入生成流程。

### 2. SSE 事件协议

[sse.py](../backend/app/api/sse.py) 将每个事件编码为 `event: <name>\ndata: <compact_json>\n\n`，响应头附带 `Cache-Control: no-cache, no-transform` 和 `X-Accel-Buffering: no`。

| 事件名 | 载荷示例 | 触发来源与含义 |
| --- | --- | --- |
| `start` | `{"messageId": "..."}` | 流建立时首条下发，通知前端 MySQL 助手消息主键 |
| `progress` | `{"stage": "query", "message": "..."}` | 由 `sse.progress_payload()` 过滤：`recognize_intent`（`recognition`）、`assess_knowledge`/`generate`（`validation`）自定义事件，以及 8 个单工具节点 `run_<tool>` 的 `on_tool_start`（`search_faq` 为 `retrieval`，其余为 `query`） |
| `delta` | `{"text": "..."}` | 仅提取 `generate` 节点发出的 `support_answer_delta` 自定义事件，属于核验前的实时正文草稿 |
| `final` | `{"text": "...", "citations": [...]}` | 捕获 `save_answer` 节点的 `on_chain_end` 输出，代表已经过引用校验并落库的权威正文与引用 |
| `handoff` | `{}` | 紧随 `final`，仅当 `save_answer` 在同事务将对话转入 `waiting` 人工队列时发送 |
| `done` | `{}` | 正常结束标记，与 `error` 互斥 |
| `error` | `{"error": "..."}` | 落库前的配置或运行异常经 `_stream_error_detail()` 脱敏为中文文案后下发 |

### 3. 异常处理与客户端取消收尾

`_message_events()` 维护标志位 `pending = True` 并用 `async with aclosing(...)` 托管 `build_support_graph().astream_events(..., version="v2")`：

- 收到 `final` 后将 `pending = False`，随后仅允许输出可选 `handoff` 与 `done`，避免尾部异常追加 `error`。
- 在 `pending == True` 期间发生异常时，将助手消息更新为 `status="error"` 并下发 `error` 事件。
- 客户端主动停止生成或中途断开连接时，退出 `finally` 块且 `pending == True`，调用 `finish_assistant_message(..., "", "stopped")` 结束占位状态，未核验草稿不入库。
- `finish_assistant_message()` 在锁会话后检查 `message.status == "streaming"`，防止极少数竞态下后到的 `stopped` 覆盖 `save_answer` 刚提交的 `complete` 结果。
