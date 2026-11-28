# 知识文档目录

本目录保存 RAG 离线建库和评估使用的演示 Markdown，涵盖商品规格、购物问答、配送、会员和售后。remote 环境准备见 [前端启动说明](../../frontend/README.md)。

## 明确导入文件清单

当前演示基线只导入 **`商品FAQ.md`**。其中的保修、安装收费、换码及运费安排也属于示例，实际执行须核对商家有效 `policies` 与员工审核结果。

以下现有文件不在该基线清单内：

| 文件 | 内容与使用限制 |
| --- | --- |
| `README.md` | 维护说明，不作为用户问答知识 |
| `退货政策.md` | 无理由退货、描述不符处理与运费审核建议 |
| `售后手册.md` | 受理、运费赔付、时限与升级阈值示例 |
| `product-faq.md` | 宠物商品购物 FAQ，含 10 元基础运费示例 |
| `product-specs.md` | MH 系列型号规格，保留评估引用的章节名称 |
| `returns-policy.md` | 另一份退货退款示例，需单独审核其适用范围 |
| `after-sales-manual.md` | 设备售后示例，时限与中文命名手册存在差异 |
| `billing-shipping.md` | 开票配送示例，含 6 元基础运费与 12 元偏远附加费 |
| `member-benefits.md` | 等级、折扣、积分与运费权益示例 |

费用和售后时限存在差异，按已确认清单导入。业务需逐项确认基础运费 6 元与 10 元、猫窝外套手洗与机洗说明，以及不同售后时限和运费责任。用于冲突识别评估时，单独记录语料清单和评估用途。

在 `backend/` 中按精确文件名导入：

```powershell
uv run --no-sync python -m scripts.build_knowledge_base import-markdown --directory ./knowledge --pattern '商品FAQ.md'
```

CLI 提供 `--directory` 和 `--pattern`，没有 `--file`。员工单文档入口也选择 `商品FAQ.md`。控制台的 `import-markdown-all` 和 CLI 缺省的 `**/*.md` 会扩大导入范围，包含本 README，当前基线使用上面的精确模式。FAQ 表导入是独立可选阶段，`import-faq` 读取 active 行，执行前先只读审阅待导入范围。

## 从文件到检索证据

1. `app/config/rag.py::knowledge_directory` 解析知识目录；`RAG_KNOWLEDGE_DIR` 的相对路径以 `backend/` 为基准。
2. `app/services/rag/indexing.py::discover_markdown_files` 按 glob 查找并排序文件；`index_markdown_directory` 保留相对路径作为来源。
3. `index_markdown_file` 按 UTF-8 读取，调用 `knowledge.py::parse_markdown_document`、`build_document_chunks`，将知识块写入 MySQL，并建立相邻块指针。此阶段不调用向量服务。
4. 单独执行向量化后，符合条件的块才进入 Milvus；需人工处理的块不会自动完成向量化。

标题应使用 `#`、`##`、`###` 层级。章节路径成为 `section_path`，上级标题形成 `category`；`build_document_chunks` 最终将块所属章节标题写入 `questions`。标准 Markdown 表格可按行拆分，每块复制表头。

`backend/evals/customer_rag_v1.jsonl` 与 `customer_workflow_v2.jsonl` 使用 `source_path` 和 `section` 引用本目录资料。修改正文时保留型号、章节名称和不同来源的事实差异；评估报告中的内容哈希和成绩对应各自记录的语料版本。

## 配置与排查

演示基线使用 bge-small-zh-v1.5、512 维、`max_seq_tokens=512`，集合为 `knowledge_demo_bge_small_512`。BGE-M3、1024 维示例属于另一套配置。新集合须配独立的新演示库；只改集合名不会将旧 MySQL 中的 `vectorized` 状态自动重置。

- 命中维护说明或清单外政策：检查实际导入清单、`--pattern` 与已入库来源；磁盘修改后还需按明确清单更新知识块。
- 章节不符或型号混用：核对 `source_path`、`section_path` 和原文；保留评估引用的完整标题。
- 文件已导入但检索不到：区分 MySQL 导入、待人工处理状态和 Milvus 向量化阶段，再核对集合与模型配置。
- 命中互相矛盾的费用或政策：记录来源及差异，交业务确认适用版本。

Markdown 导入更新知识块，业务 `policies` 单独维护。退款对话依次核对本人订单、有效商家政策和用户确认，再提交申请；员工审核与支付到账分别查询。

## 外部平台做法参考（不在本目录）

京东、淘宝、天猫的来源 URL、历史查阅日期和业务待决事项保存在 [售后政策外部参考](../../docs/售后政策外部参考.md)。该文档留在索引目录之外，供业务制定喵购自身政策时查阅。
