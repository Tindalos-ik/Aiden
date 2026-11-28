"""提供普通用户的会话、人工留言、回答评价及智能客服 SSE 流式消息接口。"""

import asyncio
import logging
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.agent.graph import build_support_graph
from app.agent.models import model_configuration_error
from app.api.deps import current_actor
from app.api.schemas import (
    CreateConversationRequest, HumanMessageRequest, MessageFeedbackRequest, StreamMessageRequest,
)
from app.api.sse import progress_payload, sse_event
from app.persistence.mysql.chat import (
    create_conversation as create_mysql_conversation,
    create_message_pair,
    finish_assistant_message,
    get_owned_conversation,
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
    conversation = get_owned_conversation(conversation_id, actor["id"])
    if not conversation:
        raise HTTPException(status_code=404, detail="会话不存在")
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="消息内容不能为空")
    try:
        pair = create_message_pair(conversation_id, actor["id"], text, body.clientMessageId)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc

    async def event_stream():
        """依次产出启动、进度、草稿和终态事件，或重放已完成的幂等回答。

        捕获外层会话、身份、消息对；不在生成期间持有数据库会话。
        只有保存结果才作为 final 发出；失败发出 error 而不再发 done。
        取消会继续传播，并在尚未完成时将助手占位消息收尾为 stopped。
        """
        answer_so_far = ""
        finished = False
        try:
            # start 也放进 try/finally；客户端若在收到首个事件后立即断开，仍会标记 stopped。
            yield sse_event("start", {"messageId": pair.assistant_message_id})

            # 完全相同的重试直接重放数据库中已完成的回答，不再插入第二条用户消息。
            if not pair.should_generate:
                # 重放不拥有这条已完成记录的状态，播放中断也不能把原回答改成 stopped。
                finished = True
                yield sse_event("final", {
                    "text": pair.replay_content, "citations": pair.replay_citations or [],
                })
                yield sse_event("done", {})
                return

            config_error = model_configuration_error()
            if config_error:
                finish_assistant_message(
                    pair.assistant_message_id,
                    conversation_id,
                    actor["id"],
                    config_error,
                    "error",
                )
                finished = True
                yield sse_event("error", {"error": config_error})
                return

            try:
                graph = build_support_graph()
                initial_state = {
                    "conversation_id": conversation_id,
                    "assistant_message_id": pair.assistant_message_id,
                    "user_id": actor["id"],
                }
                async for event in graph.astream_events(
                    initial_state, version="v2",
                    config={"metadata": {
                        "conversation_id": conversation_id,
                        "assistant_message_id": pair.assistant_message_id,
                        "aiden_source": "online",
                    }},
                ):
                    progress = progress_payload(event)
                    if progress is not None:
                        yield sse_event("progress", progress)
                    if (event.get("event") == "on_custom_event"
                            and event.get("name") == "support_answer_delta"
                            and event.get("metadata", {}).get("langgraph_node") == "generate"
                            and not finished):
                        delta = event.get("data", {}).get("text")
                        if isinstance(delta, str) and delta:
                            yield sse_event("delta", {"text": delta})
                    if (event.get("event") == "on_chain_end" and event.get("name") == "save_answer"
                            and event.get("metadata", {}).get("langgraph_node") == "save_answer"
                            and not finished):
                        output = event.get("data", {}).get("output", {})
                        answer = output.get("answer") if isinstance(output, dict) else None
                        if isinstance(answer, str):
                            answer_so_far = answer
                            # 保存已完成；从此不再拥有取消收尾权，避免迟到断线降级 complete。
                            finished = True
                            yield sse_event("final", {
                                "text": answer, "citations": output.get("citations", []),
                            })
                            if output.get("handoff_committed"):
                                yield sse_event("handoff", {})

                if not answer_so_far:
                    raise RuntimeError("模型没有生成可显示的回答。")
                finished = True
                yield sse_event("done", {})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Agent failed for conversation %s", conversation_id)
                raw_detail = str(exc).strip().lower()
                if "api_key" in raw_detail or "api key" in raw_detail or "authentication" in raw_detail:
                    detail = "模型认证失败：请检查后端模型 API Key 配置。"
                elif "connection error" in raw_detail or "connecterror" in raw_detail:
                    detail = "模型连接失败：请检查后端模型 Base URL 和本机网络连接。"
                elif "404" in raw_detail or "model_not_found" in raw_detail:
                    detail = "模型不可用：请检查后端配置的模型名称。"
                else:
                    detail = "模型暂时无法回答，请检查服务日志后重试。"
                finish_assistant_message(
                    pair.assistant_message_id,
                    conversation_id,
                    actor["id"],
                    detail,
                    "error",
                )
                finished = True
                yield sse_event("error", {"error": detail})
        finally:
            # 草稿不落库：取消前未收到保存结果时仍用空正文 stopped；仓储终态闸门
            # 保护已提交但保存事件尚未送达的 complete，不会被迟到取消降级。
            if not finished:
                finish_assistant_message(
                    pair.assistant_message_id,
                    conversation_id,
                    actor["id"],
                    answer_so_far,
                    "stopped",
                )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )
