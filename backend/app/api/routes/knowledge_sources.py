"""已认证用户查看引用所指向的原始 Markdown 文档。"""

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse

from app.api.deps import current_actor
from app.config.rag import rag_settings
from app.persistence.mysql.knowledge import get_vectorized_chunks_by_ids


router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


@router.get("/source/{chunk_id}", response_class=PlainTextResponse)
def source_document(chunk_id: str, _actor: dict = Depends(current_actor)) -> PlainTextResponse:
    """从权威分块定位知识目录内的 Markdown，返回 UTF-8 原文；来源不可用时返回 404。

    参数：
        chunk_id：引用对应的已向量化知识分块 ID，不直接作为文件路径。
        _actor：Cookie 校验得到的普通用户身份，仅用于限制接口访问。
    """
    chunks = get_vectorized_chunks_by_ids([chunk_id])
    if not chunks or chunks[0].source_type != "markdown" or not chunks[0].source_path:
        raise HTTPException(status_code=404, detail="来源原文不可用")
    root = rag_settings.knowledge_directory.resolve()
    path = (root / chunks[0].source_path).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != ".md" or not path.is_file():
        raise HTTPException(status_code=404, detail="来源原文不可用")
    return PlainTextResponse(Path(path).read_text(encoding="utf-8"))
