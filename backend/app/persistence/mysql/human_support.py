"""人工客服会话的状态转换与消息写入。

所有写入先锁定会话行，令转接、接单、留言和结束服务按同一顺序串行。
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from .chat import _conversation_from_model, _message_from_model
from .database import get_session_factory
from .models import Conversation, Message, User, utc_now_naive


def _system_message(session: Any, conversation: Conversation, content: str) -> None:
    """在当前事务追加系统消息，并刷新会话时间与列表预览。

    参数：
        session：调用方持有的事务会话。
        conversation：已由调用方锁定的会话实体。
        content：系统通知正文，预览仅保存前 120 字符。
    """
    now = utc_now_naive()
    session.add(Message(conversation_id=conversation.id, sender_role="system", content=content,
                        status="complete", created_at=now))
    conversation.updated_at = now
    conversation.last_message_preview = content[:120]


def request_handoff(conversation_id: str, user_id: str) -> dict[str, Any]:
    """锁定所属会话，将 bot 转为 waiting；已有人工状态原样返回。

    参数：
        conversation_id：申请转人工的会话主键。
        user_id：必须拥有该会话的用户主键。

    返回会话字典；会话缺失抛出 LookupError，已关闭或助手仍在生成时抛出 ValueError。
    """
    with get_session_factory().begin() as session:
        conversation = session.scalar(select(Conversation).options(selectinload(Conversation.assigned_staff))
                                      .where(Conversation.id == conversation_id, Conversation.user_id == user_id)
                                      .with_for_update())
        if conversation is None:
            raise LookupError("会话不存在")
        if conversation.status == "closed":
            raise ValueError("会话已结束，请新建会话")
        if conversation.status == "bot":
            streaming = session.scalar(select(Message.id).where(
                Message.conversation_id == conversation_id, Message.sender_role == "assistant",
                Message.status == "streaming").limit(1))
            if streaming:
                raise ValueError("智能客服仍在生成回答，请稍后再转人工")
            conversation.status = "waiting"
            _system_message(session, conversation, "已进入人工客服队列，请稍候。")
        session.flush()
        return _conversation_from_model(conversation)


def list_staff_queue(staff_id: str) -> list[dict[str, Any]]:
    """按更新时间倒序返回全部 waiting 会话及本人接管的 staff、closed 会话。

    参数：
        staff_id：用于过滤已分配会话的客服用户主键。
    """
    with get_session_factory()() as session:
        rows = session.scalars(select(Conversation)
            .options(selectinload(Conversation.assigned_staff), selectinload(Conversation.user))
            .where((Conversation.status == "waiting") | ((Conversation.status.in_(["staff", "closed"])) &
                   (Conversation.assigned_staff_id == staff_id)))
            .order_by(Conversation.updated_at.desc(), Conversation.id.desc())).all()
        result = []
        for row in rows:
            item = _conversation_from_model(row)
            item["userName"] = row.user.name
            result.append(item)
        return result


def list_staff_messages(conversation_id: str, staff_id: str) -> tuple[bool, list[dict[str, Any]]]:
    """锁定会话并验证员工访问范围，返回是否可读及按时间排序的消息。

    参数：
        conversation_id：需要读取的会话主键。
        staff_id：请求员工主键；waiting 可查看，否则须匹配分配员工。
    """
    with get_session_factory().begin() as session:
        row = session.scalar(select(Conversation).where(
            Conversation.id == conversation_id,
            (Conversation.status == "waiting") | (Conversation.assigned_staff_id == staff_id)).with_for_update())
        if row is None:
            return False, []
        messages = session.scalars(select(Message).where(Message.conversation_id == conversation_id)
                                   .order_by(Message.created_at, Message.id)).all()
        return True, [_message_from_model(item) for item in messages]


def accept_conversation(conversation_id: str, staff_id: str) -> dict[str, Any]:
    """锁定 waiting 会话并核验客服账号，写入分配关系和接入系统消息。

    参数：
        conversation_id：待接入会话主键。
        staff_id：接单客服主键，账号角色必须是 staff。

    返回会话字典；资源缺失抛出 LookupError，非 waiting 状态抛出 ValueError。
    """
    with get_session_factory().begin() as session:
        row = session.scalar(select(Conversation).where(Conversation.id == conversation_id).with_for_update())
        if row is None:
            raise LookupError("会话不存在")
        if row.status != "waiting":
            raise ValueError("会话已由其他客服接入或不在等待队列")
        staff = session.get(User, staff_id)
        if staff is None or staff.role != "staff":
            raise LookupError("客服账号不存在")
        row.status = "staff"
        row.assigned_staff_id = staff_id
        _system_message(session, row, f"{staff.name}已接入会话。")
        session.flush()
        result = _conversation_from_model(row)
        result["assignedStaffName"] = staff.name
        return result


def send_human_message(conversation_id: str, actor_id: str, role: str, content: str) -> dict[str, Any]:
    """锁定会话，核验发送者归属及人工服务状态后保存消息并更新预览。

    参数：
        conversation_id：消息所在会话主键。
        actor_id：发送者用户主键，须匹配所有者或已分配客服。
        role：调用方提供的发送角色；user 可在 waiting、staff 留言，staff 仅可在 staff 回复。
        content：消息正文，空字符串会被拒绝。

    返回消息字典；归属缺失抛出 LookupError，正文或会话状态不符抛出 ValueError。
    """
    if not content:
        raise ValueError("消息内容不能为空")
    with get_session_factory().begin() as session:
        row = session.scalar(select(Conversation).where(Conversation.id == conversation_id).with_for_update())
        if row is None or (role == "user" and row.user_id != actor_id) or (
            role == "staff" and row.assigned_staff_id != actor_id):
            raise LookupError("会话不存在")
        if (role == "user" and row.status not in {"waiting", "staff"}) or (
            role == "staff" and row.status != "staff"):
            raise ValueError("此会话当前不能发送消息")
        now = utc_now_naive()
        message = Message(conversation_id=conversation_id, sender_role=role, content=content,
                          status="complete", created_at=now)
        session.add(message)
        row.updated_at = now
        row.last_message_preview = content[:120]
        session.flush()
        return _message_from_model(message)


def close_conversation(conversation_id: str, staff_id: str) -> dict[str, Any]:
    """锁定会话，仅允许接管员工把 staff 改为 closed，并保存结束时间与通知。

    参数：
        conversation_id：需要结束服务的会话主键。
        staff_id：必须匹配分配关系的客服主键。

    返回会话字典；归属不符抛出 LookupError，非 staff 状态抛出 ValueError。
    """
    with get_session_factory().begin() as session:
        row = session.scalar(select(Conversation).options(selectinload(Conversation.assigned_staff))
                             .where(Conversation.id == conversation_id).with_for_update())
        if row is None or row.assigned_staff_id != staff_id:
            raise LookupError("会话不存在")
        if row.status != "staff":
            raise ValueError("此会话当前不能结束服务")
        row.status = "closed"
        row.ended_at = utc_now_naive()
        _system_message(session, row, "本次人工服务已结束，双方仍可查看历史消息。")
        session.flush()
        return _conversation_from_model(row)
