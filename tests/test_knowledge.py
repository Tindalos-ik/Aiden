"""通过既有 Milvus、MySQL 与聊天模型审核演示知识，需显式开启真实服务测试。"""

import os
import unittest

from aiden_demo.knowledge import DEFAULT_PUBLIC_SOURCES, KnowledgeTools
from aiden_demo.model import ChatModel


@unittest.skipUnless(
    os.environ.get("AIDEN_DEMO_RUN_SERVICE_TESTS") == "1",
    "设置 AIDEN_DEMO_RUN_SERVICE_TESTS=1 后运行既有知识服务测试",
)
class KnowledgeServiceTests(unittest.TestCase):
    """使用已发布的演示《商品FAQ》基线，依赖服务由运行环境指定。"""

    def setUp(self) -> None:
        """使用既有服务连接与本地日志收集，固定选择 BM25 进行核验。"""
        self.events: list[str] = []
        database_url = os.environ.get("AIDEN_DEMO_KNOWLEDGE_DATABASE_URL") or os.environ["DATABASE_URL"]
        self.knowledge = KnowledgeTools(
            database_url,
            embedding_base_url="",
            embedding_api_key="",
            embedding_model="",
            embedding_dimension=0,
            milvus_uri=os.environ["MILVUS_URI"],
            milvus_token=os.environ.get("MILVUS_TOKEN", ""),
            collection=os.environ["MILVUS_KNOWLEDGE_COLLECTION"],
            log=self.events.append,
            strategy="bm25",
            public_sources=DEFAULT_PUBLIC_SOURCES,
        )
        self.model = ChatModel(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=os.environ.get("OPENAI_BASE_URL", ""),
            model=os.environ["OPENAI_MODEL"],
            thinking=os.environ.get("OPENAI_THINKING_MODE", ""),
        )

    def test_fridge_warranty_is_grounded_in_original_text(self) -> None:
        """冰箱保修问题输出能追溯到 MySQL 原文的引用，日志只显示核验标志。"""
        question = "冰箱的保修期是多久"
        candidates = self.knowledge.search(question)
        self.assertTrue(candidates)
        self.assertTrue(all(item["title"].startswith("商品FAQ.md · ") for item in candidates))
        checked = self.knowledge.check_evidence(question, candidates, self.model.ask_json)
        self.assertEqual(len(checked), 1)
        original = {item["citation"]: item for item in candidates}[checked[0]["citation"]]
        self.assertIn("冰箱的保修期是多久", checked[0]["title"])
        self.assertIn(checked[0]["text"], original["text"])
        self.assertIn("1 年", checked[0]["text"])
        self.assertIn("3 年", checked[0]["text"])
        self.assertNotIn("score", checked[0])
        self.assertTrue(any("相关=是，充分=是，引用=1" in event for event in self.events))
        self.assertTrue(all(question not in event and checked[0]["text"] not in event for event in self.events))

    def test_partial_evidence_does_not_authorize_an_answer(self) -> None:
        """即使前半个问题命中，缺少延保收费证据仍不能给出结论。"""
        question = "冰箱的保修期是多久，延保十年收费多少？"
        candidates = self.knowledge.search(question)
        self.assertTrue(candidates)
        self.assertEqual(self.knowledge.check_evidence(question, candidates, self.model.ask_json), [])
        self.assertTrue(any("充分=否，引用=0" in event for event in self.events))

    def test_unrelated_query_has_no_evidence(self) -> None:
        """无匹配词的查询返回空证据，并报告相关性与充分性都未满足。"""
        question = "xylophone niobium quasar"
        candidates = self.knowledge.search(question)
        self.assertEqual(candidates, [])
        self.assertEqual(self.knowledge.check_evidence(question, candidates, self.model.ask_json), [])
        self.assertTrue(any("相关=否，充分=否，引用=0" in event for event in self.events))
