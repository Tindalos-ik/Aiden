# Aiden 终端客服演示

在 `demo` 目录运行：

```powershell
uv run aiden_demo
```

先问「我最近买了什么？」，再接着问「第二单发货了吗？」「那单现在到哪了？」。输入 `/exit` 退出。

## 首次配置

准备 Windows x64、CPython 3.12、uv 和本地依赖缓存。uv 按[项目锁](uv.lock)离线准备环境。

首次把[配置模板](.env.example)复制为 `.env`，填写 MySQL 连接、顾客 ID 和聊天模型地址、名称、密钥。要问商品知识，再填写 Milvus、公开知识清单和向量服务；只用关键词检索时，设置 `AIDEN_DEMO_KNOWLEDGE_STRATEGY=bm25`。启动时自动读取 `.env`，已有进程变量优先。

## 源码导读

- [终端入口](aiden_demo/__main__.py)：读取配置，收发消息，显示进度。
- [会话编排](aiden_demo/session.py)：理解问题，选择工具，记住最近选中的订单。
- [订单工具](aiden_demo/orders.py)：查当前顾客的订单、物流、售后和工单。
- [知识工具](aiden_demo/knowledge.py)：检索商品资料，核对引文。
