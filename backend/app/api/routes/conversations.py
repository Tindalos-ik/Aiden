"""提供普通用户的会话、人工留言、回答评价及智能客服 SSE 流式消息接口。"""

import logging
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from openai import APIConnectionError, APIStatusError, AuthenticationError, NotFoundError

from app.agent.graph import build_support_graph
from app.agent.models import model_configuration_error
from app.api.deps import current_actor
from app.api.schemas import (
    CreateConversationRequest, HumanMessageRequest, MessageFeedbackRequest, StreamMessageRequest,
)
from app.api.sse import draft_delta, progress_payload, saved_answer, sse_event
from app.persistence.mysql.chat import (
    EmptyMessageError,
    MessagePair,
    MessagePairConflict,
    MessagePairNotFound,
    create_conversation as create_mysql_conversation,
    create_message_pair,
    finish_assistant_message,
    list_owned_messages,
    list_user_conversations,
    submit_message_feedback,
)
from app.persistence.mysql.human_support import request_handoff, send_human_message


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/conversations", tags=["conversations"])


@router.post("/{conversation_id}/handoff")
def handoff(conversation_id: str, actor: dict = Depends(current_actor)) -> dict[str, Any]:
    """将用户会话申请加入实时人工队列，返回处理结果；与登记工单独立。

    会话不存在返回 404，当前状态不允许操作返回 409。

    参数：
        conversation_id：路径中的目标会话 ID，由仓储校验用户归属。
        actor：Cookie 会话校验得到的普通用户身份，提供归属校验所需的用户 ID。
    """
    try:
        return request_handoff(conversation_id, actor["id"])
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{conversation_id}/messages")
def send_user_human_message(conversation_id: str, body: HumanMessageRequest,
                            actor: dict = Depends(current_actor)) -> dict[str, Any]:
    """在 waiting/staff 阶段写入用户留言并返回消息，不触发智能回答。

    空白正文返回 422，会话不存在返回 404，状态冲突返回 409。

    参数：
        conversation_id：路径中的目标会话 ID。
        body：客户端提交的人工阶段留言，正文会去除首尾空白。
        actor：Cookie 会话校验得到的普通用户身份，限定可写入的会话。
    """
    if not body.text.strip():
        raise HTTPException(status_code=422, detail="消息内容不能为空")
    try:
        return send_human_message(conversation_id, actor["id"], "user", body.text.strip())
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("")
def conversations(actor: dict = Depends(current_actor)) -> list[dict[str, Any]]:
    """返回当前 Cookie 用户拥有的会话列表。

    参数：
        actor：Cookie 会话校验得到的普通用户身份，按其 ID 查询会话。
    """
    return list_user_conversations(actor["id"])


@router.post("", status_code=status.HTTP_201_CREATED)
def create_conversation(
    _body: CreateConversationRequest, actor: dict = Depends(current_actor)
) -> dict[str, Any]:
    """创建归属当前用户的 MySQL 会话，返回会话资料及 HTTP 201。

    参数：
        _body：已通过请求模型校验的空请求体，当前不含创建选项。
        actor：Cookie 会话校验得到的普通用户身份，作为新会话所有者。
    """
    return create_mysql_conversation(actor["id"])


@router.get("/{conversation_id}/messages")
def messages(conversation_id: str, actor: dict = Depends(current_actor)) -> list[dict[str, Any]]:
    """返回会话历史；仓储在 SQL 中同时校验会话和用户 ID，无权访问时返回 404。

    参数：
        conversation_id：路径中的目标会话 ID。
        actor：Cookie 会话校验得到的普通用户身份，限定历史消息归属。
    """
    owned, result = list_owned_messages(conversation_id, actor["id"])
    if not owned:
        raise HTTPException(status_code=404, detail="会话不存在")
    return result


@router.post("/{conversation_id}/messages/{message_id}/feedback")
def message_feedback(
    conversation_id: str,
    message_id: str,
    body: MessageFeedbackRequest,
    actor: dict = Depends(current_actor),
) -> dict[str, str]:
    """评价当前用户会话中已完成的助手回答；相同评分重试幂等。

    返回保存结果；会话或消息不存在返回 404，不满足评价条件返回 409。

    参数：
        conversation_id：路径中的消息所属会话 ID。
        message_id：路径中被评价的助手消息 ID。
        body：客户端选择的满意或不满意评分。
        actor：Cookie 会话校验得到的普通用户身份，用于校验会话归属。
    """
    try:
        return submit_message_feedback(conversation_id, actor["id"], message_id, body.rating)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="会话或消息不存在") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{conversation_id}/messages/stream")
async def stream_message(
    conversation_id: str,
    body: StreamMessageRequest,
    actor: dict = Depends(current_actor),
) -> StreamingResponse:
    """先原子落库用户消息和助手占位行，再在无 Session 的状态下生成 SSE。

    start 的 messageId 是 MySQL 助手行主键；delta 是未核验的实时正文草稿，
    final 是核验并落库后的权威正文和引用。error/done 互斥；断线只收尾数据库。

    参数：
        conversation_id：路径中的目标会话 ID，必须归属当前用户。
        body：用户正文及可选的客户端消息幂等键，正文去除首尾空白后不能为空。
        actor：Cookie 会话校验得到的普通用户身份，作为消息归属与图运行身份。

    返回 SSE 响应；建流前不存在的会话、空白消息和状态冲突分别返回 404、422、409。
    """
    user_id = actor["id"]
    try:
        pair = create_message_pair(conversation_id, user_id, body.text, body.clientMessageId)
    except MessagePairNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except EmptyMessageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except MessagePairConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return StreamingResponse(
        _message_events(conversation_id, user_id, pair),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


class _MissingModelConfiguration(RuntimeError):
    """模型配置缺失，保留可直接展示的配置提示。"""


def _stream_error_detail(exc: Exception) -> str:
    """根据模型 SDK 的异常类型选择 SSE 错误文案，隐藏内部异常细节。

    参数：
        exc：流式生成期间抛出的异常，原始详情仅进入服务日志。
    """
    if isinstance(exc, _MissingModelConfiguration):
        return str(exc)
    if isinstance(exc, AuthenticationError):
        return "模型认证失败：请检查后端模型 API Key 配置。"
    if isinstance(exc, APIConnectionError):
        return "模型连接失败：请检查后端模型 Base URL 和本机网络连接。"
    if isinstance(exc, NotFoundError) or (
        isinstance(exc, APIStatusError) and exc.code == "model_not_found"
    ):
        return "模型不可用：请检查后端配置的模型名称。"
    return "模型暂时无法回答，请检查服务日志后重试。"


async def _public_graph_events(
    events: AsyncGenerator[dict[str, Any], None], conversation_id: str,
) -> AsyncGenerator[tuple[str, dict[str, Any]], None]:
    """筛选图事件并结束 SSE；取得已保存答复后，尾部运行故障只记录日志。

    参数：
        events：本轮 LangGraph v2 事件流，退出时关闭。
        conversation_id：用于关联尾部故障日志的会话主键。
    """
    finalized = False
    try:
        async with aclosing(events):
            async for event in events:
                if finalized:
                    continue
                if (progress := progress_payload(event)) is not None:
                    yield "progress", progress
                elif (delta := draft_delta(event)) is not None:
                    yield "delta", {"text": delta}
                elif (saved := saved_answer(event)) is not None:
                    finalized = True
                    yield "final", {"text": saved["answer"], "citations": saved.get("citations", [])}
                    if saved.get("handoff_committed"):
                        yield "handoff", {}
    except Exception:
        if not finalized:
            raise
        logger.exception("Graph failed after saving the answer for conversation %s", conversation_id)

    if not finalized:
        raise RuntimeError("客服图未返回已保存的回答。")
    yield "done", {}


async def _message_events(conversation_id: str, user_id: str, pair: MessagePair) -> AsyncIterator[str]:
    """重放已完成回答，或运行客服图并发送草稿、保存结果及唯一的结束事件。

    参数：
        conversation_id：已通过归属校验的聊天会话主键。
        user_id：当前已认证用户主键，随图状态和消息收尾写入传递。
        pair：仓储返回的用户/助手消息对，包括幂等重放数据或新建占位行。
    """
    start = sse_event("start", {"messageId": pair.assistant_message_id})
    if not pair.should_generate:
        # 重放不拥有已完成记录的状态，断线时无需写回。
        yield start
        yield sse_event("final", {"text": pair.replay_content, "citations": pair.replay_citations or []})
        yield sse_event("done", {})
        return

    pending = True
    try:
        yield start
        if config_error := model_configuration_error():
            raise _MissingModelConfiguration(config_error)

        ids = {"conversation_id": conversation_id, "assistant_message_id": pair.assistant_message_id}
        events = build_support_graph().astream_events(
            {**ids, "user_id": user_id}, version="v2",
            config={"metadata": {**ids, "aiden_source": "online"}},
        )
        async with aclosing(_public_graph_events(events, conversation_id)) as public_events:
            async for name, payload in public_events:
                if name == "final":
                    pending = False
                yield sse_event(name, payload)
    except Exception as exc:
        if not isinstance(exc, _MissingModelConfiguration):
            logger.exception("Agent failed for conversation %s", conversation_id)
        # 已提交的结果仍是终态；输出编码错误继续交给 ASGI 日志，不再向客户端追加 error。
        if not pending:
            raise
        detail = _stream_error_detail(exc)
        pending = False
        finish_assistant_message(pair.assistant_message_id, conversation_id, user_id, detail, "error")
        yield sse_event("error", {"error": detail})
    finally:
        if pending:
            # 草稿不落库；数据库终态闸门保护已提交、但事件尚未到达的回答。
            finish_assistant_message(pair.assistant_message_id, conversation_id, user_id, "", "stopped")
