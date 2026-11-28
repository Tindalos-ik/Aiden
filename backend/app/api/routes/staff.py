"""站内人工客服工作台接口；全部使用现有员工 Cookie 身份。"""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import current_staff
from app.api.schemas import HumanMessageRequest
from app.persistence.mysql.human_support import (
    accept_conversation, close_conversation, list_staff_messages,
    list_staff_queue, send_human_message,
)

router = APIRouter(prefix="/api/staff", tags=["staff"])


@router.get("/queue")
def queue(actor: dict = Depends(current_staff)) -> list[dict[str, Any]]:
    """返回当前员工可见的人工服务队列。

    参数：
        actor：由有效 Cookie 和 staff 角色校验得到的员工身份。
    """
    return list_staff_queue(actor["id"])


@router.get("/conversations/{conversation_id}/messages")
def messages(conversation_id: str, actor: dict = Depends(current_staff)) -> list[dict[str, Any]]:
    """返回员工有权查看的会话消息；不可访问时返回 404。

    参数：
        conversation_id：路径中的人工服务会话 ID。
        actor：Cookie 校验得到的员工身份，提供队列访问校验使用的员工 ID。
    """
    allowed, result = list_staff_messages(conversation_id, actor["id"])
    if not allowed:
        raise HTTPException(status_code=404, detail="会话不存在")
    return result


@router.post("/conversations/{conversation_id}/accept")
def accept(conversation_id: str, actor: dict = Depends(current_staff)) -> dict[str, Any]:
    """接入人工服务会话并返回结果；不存在返回 404，状态冲突返回 409。

    参数：
        conversation_id：路径中待接入的会话 ID。
        actor：Cookie 校验得到的员工身份，作为接待员工。
    """
    try:
        return accept_conversation(conversation_id, actor["id"])
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/conversations/{conversation_id}/messages")
def send_message(conversation_id: str, body: HumanMessageRequest,
                 actor: dict = Depends(current_staff)) -> dict[str, Any]:
    """写入员工人工回复并返回消息；空白正文返回 422，缺失或冲突返回 404/409。

    参数：
        conversation_id：路径中的人工服务会话 ID。
        body：员工提交的回复正文，保存前去除首尾空白。
        actor：Cookie 校验得到的员工身份，作为消息发送者并参与权限校验。
    """
    if not body.text.strip():
        raise HTTPException(status_code=422, detail="消息内容不能为空")
    try:
        return send_human_message(conversation_id, actor["id"], "staff", body.text.strip())
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/conversations/{conversation_id}/close")
def close(conversation_id: str, actor: dict = Depends(current_staff)) -> dict[str, Any]:
    """关闭员工接待的会话并返回结果；不存在返回 404，状态冲突返回 409。

    参数：
        conversation_id：路径中待关闭的会话 ID。
        actor：Cookie 校验得到的员工身份，用于校验操作权限。
    """
    try:
        return close_conversation(conversation_id, actor["id"])
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
