"""从调用者的环境读取连接参数，分别构造模型及按需工具配置。"""

import os
from collections.abc import Callable

from .model import ChatModel


def _required(name: str) -> str:
    """读取必填环境变量 name；值为空时只报变量名。"""
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"缺少 {name}")
    return value


class Settings:
    """固定可信操作员设置的顾客；会话与模型无法更改身份。"""

    def __init__(self) -> None:
        """读取业务库与固定顾客配置；其他服务参数在首次使用时校验。"""
        self.database_url = _required("DATABASE_URL")
        self.customer_id = _required("AIDEN_DEMO_CUSTOMER_ID")

    def chat(self) -> ChatModel:
        """建立配置的聊天客户端，不发起请求。"""
        return ChatModel(
            api_key=_required("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL", "").strip(),
            model=_required("OPENAI_MODEL"),
            thinking=os.getenv("OPENAI_THINKING_MODE", "").strip(),
        )

    def knowledge(self, log: Callable[[str], None]):
        """按需创建知识客户端；log 接收安全的检索进度。"""
        from .knowledge import KnowledgeTools

        strategy = os.getenv("AIDEN_DEMO_KNOWLEDGE_STRATEGY", "hybrid").strip()
        configured_sources = os.getenv("AIDEN_DEMO_PUBLIC_KNOWLEDGE", "商品FAQ.md")
        public_sources = tuple(part.strip() for part in configured_sources.split(",") if part.strip())
        if not public_sources:
            raise ValueError("公开知识清单不能为空")
        return KnowledgeTools(
            database_url=os.getenv("AIDEN_DEMO_KNOWLEDGE_DATABASE_URL", "").strip() or self.database_url,
            embedding_base_url=_required("EMBEDDING_BASE_URL") if strategy == "hybrid" else "",
            embedding_api_key=os.getenv("EMBEDDING_API_KEY", "").strip(),
            embedding_model=_required("EMBEDDING_MODEL") if strategy == "hybrid" else "",
            embedding_dimension=int(_required("EMBEDDING_DIMENSION")) if strategy == "hybrid" else 0,
            milvus_uri=_required("MILVUS_URI"),
            milvus_token=os.getenv("MILVUS_TOKEN", "").strip(),
            collection=_required("MILVUS_KNOWLEDGE_COLLECTION"),
            public_sources=public_sources,
            strategy=strategy,
            log=log,
        )
