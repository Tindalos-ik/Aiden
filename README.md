# Aiden 终端客服演示

输入自然语言即可查询固定顾客的订单、物流、售后和工单，或询问商品知识。可以接着说「第二笔的物流」或「那一单现在到哪了」。会话保存在当前进程内，退出后清除。终端只提供只读查询。

## 启动

需要 Windows x64、现有 CPython 3.12 和 uv 缓存，以及可访问的 MySQL 与 OpenAI 兼容对话模型。知识咨询还需已有的 Milvus 集合和配套 MySQL 知识表。启动前无需运行 Aiden Web 服务。

### 已准备好环境

如果依赖已同步、`.env` 已配置，直接在本工作树根目录启动：

```powershell
uv run --no-sync --offline --env-file .env python -B -m aiden_demo
```

### 首次准备

在本工作树根目录执行。仅在缺少 `.venv` 时创建环境，仅在缺少 `.env` 时复制配置模板：

```powershell
if (-not (Test-Path -LiteralPath .venv)) {
    uv venv --offline --no-python-downloads --python 3.12
}
uv pip sync --offline --no-python-downloads --only-binary ':all:' pylock.toml
if (-not (Test-Path -LiteralPath .env)) {
    Copy-Item -LiteralPath .env.example -Destination .env
}
```

在本地配置中填写 [.env.example](.env.example) 列出的参数，完成后执行上面的启动命令：

- `DATABASE_URL`：现有业务 MySQL，建议使用具备所需查询权限的专用只读账户；`AIDEN_DEMO_CUSTOMER_ID`：库内已有的演示顾客 ID。仅可信操作者可配置该环境。
- `OPENAI_BASE_URL`、`OPENAI_MODEL`、`OPENAI_API_KEY`：获准接收此次演示数据的聊天模型。`OPENAI_THINKING_MODE` 留空时使用提供方默认值；像 DeepSeek 这样的兼容服务可显式设置 `disabled`。
- `MILVUS_URI`、`MILVUS_KNOWLEDGE_COLLECTION`：已建索引的 Milvus REST 地址与集合。向量主键须对应 MySQL 当前有效的知识块。可设置 `AIDEN_DEMO_KNOWLEDGE_DATABASE_URL` 单独连接知识库；空值沿用业务库。`AIDEN_DEMO_PUBLIC_KNOWLEDGE` 是经批准可对外展示并发送给模型的 Markdown 相对路径清单，逗号分隔。
- 默认 `hybrid` 模式要求 `EMBEDDING_BASE_URL`、`EMBEDDING_MODEL`、`EMBEDDING_DIMENSION` 与建库环境一致。若只准备了 Milvus 中文稀疏索引，显式设置 `AIDEN_DEMO_KNOWLEDGE_STRATEGY=bm25`，无需向量编码服务。检索故障会结束当前会话。

可以直接输入「列一下我最近的订单」「第二笔订单的物流呢？」「冰箱的整机保修多久？」。`/exit` 或输入结束（EOF）可退出。脚本可将 UTF-8 问题逐行送入标准输入：客服答复走标准输出，阶段、工具与简要状态走标准错误。请勿输入电话、地址、密钥等隐私。终端不会持久化聊天；如果主动重定向输出，请妥善处理读取到的业务摘要。

## 源码导读

1. [终端入口](aiden_demo/__main__.py) 固定顾客并建立一次会话，逐行收发问题。运行错误仅显示阶段与异常类型。
2. [会话编排](aiden_demo/session.py) 保留近期脱敏历史和已验证的本地订单焦点；[意图识别](aiden_demo/intent.py) 把一轮问题拆成至多四项。模型只提议固定意图；[隐私边界](aiden_demo/privacy.py) 将当前输入中的业务编号替换成一次性别名，模型和进度日志都不接触真实编号。
3. [交易工具](aiden_demo/orders.py) 在只读 MySQL 事务中应用固定的顾客归属条件，按需读取订单、物流、售后与工单。响应用本地列表序号连接多轮，不向模型发送顾客身份、运单号、地址或工单描述。
4. [知识工具](aiden_demo/knowledge.py) 先查询 Milvus，再回 MySQL 核验公开来源、当前向量状态和原文。模型判断相关性与充分性，代码核对引用编号与逐字摘录；不足时显示固定说明。生成仅接收本轮工具事实和已核验证据，知识回答附演示资料来源。
5. [运行配置](aiden_demo/settings.py) 与 [模型连接](aiden_demo/model.py) 可独立指向授权服务。[pylock.toml](pylock.toml) 是 uv 为本机平台生成的锁，`--no-sync` 用于运行已同步环境。

## 真实知识集成测试

知识测试需要真实模型、Milvus BM25 中文索引与配套 MySQL 知识原文。先按上文配置包含公开商品 FAQ 的已建库集合，再从本工作树运行：

```powershell
$env:AIDEN_DEMO_RUN_SERVICE_TESTS = '1'
uv run --no-sync --offline --env-file .env python -B -m unittest discover -s tests -p test_knowledge.py -v
```
