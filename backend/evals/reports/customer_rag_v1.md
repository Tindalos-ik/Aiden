# 客服知识库四策略评估：v1 历史报告

## 数据来源与运行范围

数值来自 [customer_rag_v1.json](customer_rag_v1.json)，逐题召回、原始答案和 Faithfulness 评审原因均保留在该文件。原题集共 15 题：12 道可回答、3 道库外题；easy 4、medium 6、hard 5。可回答题的 ground truth 定位到文件和章节，四策略共 60 次检索与答案评审。

原文记录的运行环境为 Milvus 2.5.0、knowledge_bm25 集合、84 条有效 chunk；dense 使用 bge-small-zh-v1.5 / 512 维，CPU 本地 bge-reranker-v2-m3 精排，deepseek-flash 评审 Faithfulness。本次实验未使用 1024 维 BGE-M3 dense。

旧 JSON 顶层直接记录 dataset 路径、collection 和 faithfulness_judge，没有新版 metadata、dataset hash 和完整模型/语料快照。上面的服务版本、块数和 dense 配置沿用原 Markdown 运行记录；阅读时按历史环境解释。

## 总体指标

Recall/MRR 的分母为 12 道可回答题。Recall@K 计算前 K 条结果对目标章节的平均覆盖率，多证据题按两个目标章节分别计数；MRR 使用首个目标章节的倒数排名。Faithfulness 统计全部 15 题，库外拒答率统计 3 道库外题。

| 策略 | Recall@1 | Recall@5 | Recall@10 | MRR | Faithfulness | 库外拒答率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 纯向量 | 0.5000 | 0.9167 | 1.0000 | 0.7292 | 1.0000 | 1.0000 |
| 纯 BM25 | 0.7083 | 1.0000 | 1.0000 | 0.8472 | 1.0000 | 1.0000 |
| 混合 RRF | 0.7500 | 1.0000 | 1.0000 | 0.9028 | 1.0000 | 1.0000 |
| 混合 + Rerank | 0.8333 | 1.0000 | 1.0000 | 0.9583 | 1.0000 | 1.0000 |

## 按问题类型

单元格为 Recall@1 / MRR，库外题列拒答率。

| 类型（题数） | 纯向量 | 纯 BM25 | 混合 RRF | 混合 + Rerank |
| --- | ---: | ---: | ---: | ---: |
| 具体型号（4） | 0.0000 / 0.3125 | 1.0000 / 1.0000 | 0.5000 / 0.7083 | 1.0000 / 1.0000 |
| 口语问法（2） | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| 政策边界（4） | 0.7500 / 0.8750 | 0.5000 / 0.7083 | 1.0000 / 1.0000 | 0.7500 / 0.8750 |
| 多证据（2） | 0.5000 / 1.0000 | 0.2500 / 0.6667 | 0.5000 / 1.0000 | 0.5000 / 1.0000 |
| 库外拒答率（3） | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

按难度的完整指标位于 JSON `strategies.*.by_difficulty`。具体型号的四题，BM25 和混合精排均把目标章节排到第一；政策边界桶中，混合 RRF 的指标高于混合精排。

## 如何解释这些结果

混合精排在该样本总体 Recall@1 和 MRR 最高，型号关键词也显示出 BM25 的价值。结论范围限于这次题集、语料和模型；15 题样本适合观察具体错误，无法推算线上业务胜率。

Faithfulness=1.0000 表示评审模型认为答案事实获得当次召回证据支持，纯拒答也可得 1 分。该指标未同时衡量完整性或来源政策授权。语料中 product-faq.md 的未满 99 元运费为 10 元，billing-shipping.md 为 6 元，本次 Faithfulness 未检测该冲突。退货政策.md 含退款时效参考范围，生成提示限制具体到账承诺，应结合逐题答案阅读。

三道政策题曾以 returns-policy.md 作为 gold；历史处理将其修正到实际入库的退货政策.md，然后只用保存召回重算检索指标，生成答案及其评审结果保持原样。当前表格沿用该次重算后的值，原始 JSON 未在本次文档改写中修改。

## 历史命令

下面保留旧环境的参数来源，**当前 checkout 不执行这些命令**。现在同名 customer_rag_v1.jsonl 已是 customer_rag_v2 扩展题集，runner 也改用 schema v2 与题集 hash 校验。新实验请使用 [评估说明](../../../docs/评估说明.md) 的 offline/online 入口，并写新报告。

旧运行从 backend 目录执行，参数为：

```powershell
$env:MILVUS_URI = 'http://127.0.0.1:19531'
$env:RAG_RERANKER_MODEL = 'D:\hf-cache\bge-reranker-v2-m3'
$env:HF_HOME = 'D:\hf-cache'
.\.venv\Scripts\python.exe -m evals.run_customer_rag --collection knowledge_bm25 --report evals/reports/customer_rag_v1.json
```

旧环境从已保存报告重算检索指标的参数为：

```powershell
.\.venv\Scripts\python.exe -m evals.run_customer_rag --recompute-from evals/reports/customer_rag_v1.json --report evals/reports/customer_rag_v1.json
```

现有 [`recompute_report()`](../run_customer_rag.py) 要求 schema_version=2、题集 hash 相同、题目/策略集合完整，因此会拒绝把此历史报告重算为当前新基线。当前检索源码导航见 [RAG](../../../docs/RAG.md)、[Milvus](../../../docs/Milvus.md)；新版报告的 MySQL/Milvus 双 manifest、来源交集和指标契约见 [评估说明](../../../docs/评估说明.md)。
