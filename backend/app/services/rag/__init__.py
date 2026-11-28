"""知识处理与检索（RAG）服务包。

子模块分工：

* `length`：token 计量与句子边界，切分长度判断的唯一来源；
* `chunking`：结构感知切分，负责“不切半句、超长章节递归、表格按行分块”；
* `knowledge`：Markdown 章节解析与知识块构建（含 FAQ 行）；
* `embedding_text`：向量化文本的唯一拼接格式；
* `embedding`：BGE-M3 dense 向量客户端；
* `indexing`：建库编排（MySQL -> BGE-M3 -> Milvus -> 回填状态）；
* `retrieval`：在线多路召回、权威正文校验与可选重排；
* `sanitization` / `extraction`：对话脱敏、模型问答抽取及候选规则校验；
* `conversation_mining`：历史对话批次处理与候选暂存；
* 管理控制台相关模块：知识审核、运行控制及评估检查点管理。

解析、切分与抽取本身不写正式知识；数据库写入、向量同步及审核由对应编排模块承担。
"""
