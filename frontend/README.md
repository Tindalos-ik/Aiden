# 前端启动说明

## 本地启动

**只体验页面。** 准备 Node.js/npm，在仓库根目录运行：

```powershell
if (!(Test-Path frontend/node_modules)) { npm --prefix frontend ci --offline }
$env:VITE_API_MODE = 'mock'
npm --prefix frontend run dev
```

打开终端显示的地址，通常是 [http://localhost:5173](http://localhost:5173)。点击登录页的演示身份即可进入。订单、对话和售后使用[示例数据](src/data/demoData.ts)，业务记录保存在浏览器，身份按标签页区分。账号菜单可重置演示数据。

**连接实际客服服务。** 按[根目录说明](../README.md#本地启动)启动整套应用。若 FastAPI 已经运行，单独启动前端时在同一个 PowerShell 窗口运行：

```powershell
$env:VITE_API_MODE = 'remote'
$env:VITE_API_BASE_URL = '/api'
$env:VITE_API_PROXY_TARGET = 'http://127.0.0.1:8000'
npm --prefix frontend run dev
```

把代理地址改为实际 API 地址。`remote` 从 MySQL 读取数据，使用服务端账号登录。同站点的普通标签页共享登录状态，同时登录用户和员工可使用不同浏览器或独立的隐私会话。

## 业务示例与员工登录

整套应用首次启动会创建两个普通演示账号。想体验带订单的账号，在 MySQL 初始化表后，从仓库根目录导入 [sql/test.sql](../sql/test.sql)。下例使用默认数据库名和用户名 `aiden`，请按本机配置调整：

```powershell
docker compose --env-file deploy/.env.mysql -f deploy/compose.mysql.yml cp sql/test.sql mysql:/tmp/aiden-demo.sql
docker compose --env-file deploy/.env.mysql -f deploy/compose.mysql.yml exec mysql mysql -u aiden -p --database=aiden
```

在 MySQL 客户端先用 `SELECT DATABASE();` 确认目标库，再运行 `SOURCE /tmp/aiden-demo.sql;`。样例订单、物流与售后记录属于 `sql.customer@aiden.test`，演示密码为 `aiden123`。

创建员工前，在 PowerShell 中设置 `AIDEN_STAFF_EMAIL`、`AIDEN_STAFF_NAME` 和 `AIDEN_STAFF_PASSWORD`（至少 12 个字符）。从仓库根目录运行：

```powershell
uv --directory backend run --no-sync python -m scripts.init_staff_user
```

在登录页选「客服员工」，使用刚设置的账号和密码登录。

## 知识问答与前端开发

按[根目录说明](../README.md#配置和依赖)准备检索服务，按[知识文档清单](../backend/knowledge/README.md)导入 `商品FAQ.md`，再执行[建库与向量化命令](../docs/RAG与知识库.md#命令行操作指南)。

从仓库根目录运行 `npm --prefix frontend run build` 构建，运行 `npm --prefix frontend run preview` 预览构建产物。用户工作台在 `/app`，员工工作台在 `/staff`，两者的售后与工单入口分别是 `/app/service` 和 `/staff/service`。页面和接口结构见[前端架构](../docs/前端架构.md)。
