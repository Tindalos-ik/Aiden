"""MySQL 鉴权与对话数据访问层。

每个函数都自行创建短生命周期的 SQLAlchemy Session，并在返回前关闭它。尤其是
Agent 的流式模型调用只会拿到这里返回的普通 Python 数据，不会持有同步 Session
跨越任何模型 await。写操作通过单个事务提交，出错时由上下文管理器自动回滚。
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal
from uuid import uuid4

from sqlalchemy import and_, delete, func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.config.settings import settings

from .database import get_session_factory
from .models import Conversation, LoginSession, LowConfidenceQuestion, Message, User, utc_now_naive

MessageStatus = Literal["complete", "streaming", "error", "stopped"]


def _utc_naive(value: datetime) -> datetime:
    """将有时区时间归一到 UTC 后移除时区；无时区值原样返回。

    参数：
        value：需要写入 MySQL DATETIME 的时间。
    """
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def _iso_utc(value: datetime | None) -> str | None:
    """把可空时间序列化为 UTC ISO 8601 字符串，空值返回 None。

    参数：
        value：数据库 UTC 时间；无时区时按 UTC 解释。
    """
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.isoformat().replace("+00:00", "Z")


def _actor_from_user(user: User) -> dict[str, Any]:
    """返回前端用户字段，不包含密码盐、摘要或内部关系。

    参数：
        user：已查询的用户实体。
    """
    return {"id": user.id, "name": user.name, "role": user.role, "email": user.email}


def _conversation_from_model(conversation: Conversation) -> dict[str, Any]:
    """返回驼峰命名的会话字段及已分配客服姓名。

    参数：
        conversation：当前 Session 内可读取客服关系的会话实体。
    """
    staff = conversation.assigned_staff
    return {
        "id": conversation.id,
        "userId": conversation.user_id,
        "subject": conversation.subject,
        "status": conversation.status,
        "createdAt": _iso_utc(conversation.created_at),
        "updatedAt": _iso_utc(conversation.updated_at),
        "assignedStaffId": conversation.assigned_staff_id,
        "assignedStaffName": staff.name if staff else None,
        "lastMessagePreview": conversation.last_message_preview,
    }


def _message_from_model(message: Message) -> dict[str, Any]:
    """转换消息角色、时间与引用字段，返回前端消息字典。

    参数：
        message：待序列化的消息实体。
    """
    return {
        "id": message.id,
        "conversationId": message.conversation_id,
        "role": message.sender_role,
        "content": message.content,
        "citations": message.citations or [],
        "createdAt": _iso_utc(message.created_at),
        "feedback": message.feedback,
        "status": message.status,
    }


def _password_hash(password: str, salt: str) -> str:
    """计算兼容演示数据库的 PBKDF2-SHA256 摘要；盐格式错误时抛出 ValueError。

    参数：
        password：待校验的明文密码，仅用于本次摘要计算。
        salt：十六进制编码的密码盐。
    """
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), 180_000
    ).hex()


def verify_user(account: str, password: str, role: str) -> dict[str, Any] | None:
    """按邮箱和角色取凭据，关闭连接后校验密码；不匹配或盐无效返回 None。

    参数：
        account：登录邮箱，查询前去除两端空白并忽略大小写。
        password：待校验的明文密码。
        role：必须与账号记录一致的登录角色。
    """
    with get_session_factory()() as session:
        user = session.scalar(
            select(User).where(func.lower(User.email) == account.strip().lower(), User.role == role)
        )
        if user is None or not user.password_salt or not user.password_hash:
            return None
        user_data = (user.id, user.name, user.role, user.email, user.password_salt, user.password_hash)

    # PBKDF2 有意放在 Session 关闭之后，避免密码校验期间占用数据库连接。
    user_id, name, user_role, email, salt, expected = user_data
    try:
        actual = _password_hash(password, salt)
    except ValueError:
        return None
    if not secrets.compare_digest(actual, expected):
        return None
    return {"id": user_id, "name": name, "role": user_role, "email": email}


def create_session(user_id: str) -> tuple[str, str]:
    """生成 Cookie 令牌，事务内清理过期记录并保存摘要，返回明文令牌及到期字符串。

    参数：
        user_id：登录会话所属用户的数据库主键。
    """
    token = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(seconds=settings.session_ttl_seconds)
    record = LoginSession(
        token_hash=hashlib.sha256(token.encode("utf-8")).hexdigest(),
        user_id=user_id,
        created_at=_utc_naive(now),
        expires_at=_utc_naive(expires_at),
    )
    with get_session_factory().begin() as session:
        session.execute(delete(LoginSession).where(LoginSession.expires_at <= _utc_naive(now)))
        session.add(record)
    return token, _iso_utc(expires_at) or ""


def get_user_for_session(token: str | None) -> dict[str, Any] | None:
    """按令牌摘要和有效期读取用户；空令牌、失效令牌均返回 None。

    参数：
        token：Cookie 中的明文登录令牌，可为空。
    """
    if not token:
        return None
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now = utc_now_naive()
    with get_session_factory()() as session:
        user = session.scalar(
            select(User)
            .join(LoginSession, LoginSession.user_id == User.id)
            .where(LoginSession.token_hash == token_hash, LoginSession.expires_at > now)
        )
        return _actor_from_user(user) if user else None


def delete_session(token: str | None) -> None:
    """在短事务内按摘要删除登录记录；不保存令牌明文，空值不操作。

    参数：
        token：需要注销的 Cookie 明文令牌。
    """
    if not token:
        return
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with get_session_factory().begin() as session:
        session.execute(delete(LoginSession).where(LoginSession.token_hash == token_hash))


def list_user_conversations(user_id: str) -> list[dict[str, Any]]:
    """按用户归属读取会话，预加载客服关系，按更新时间和主键倒序返回。

    参数：
        user_id：当前用户主键，直接用于 SQL 归属过滤。
    """
    with get_session_factory()() as session:
        conversations = session.scalars(
            select(Conversation)
            .options(selectinload(Conversation.assigned_staff))
            .where(Conversation.user_id == user_id)
            .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
        ).all()
        return [_conversation_from_model(item) for item in conversations]


def create_conversation(user_id: str) -> dict[str, Any]:
    """事务内创建 bot 状态会话，返回前端字段。

    参数：
        user_id：新会话所有者的用户主键。
    """
    now = utc_now_naive()
    conversation = Conversation(
        id=str(uuid4()),
        user_id=user_id,
        subject="新建会话",
        status="bot",
        created_at=now,
        updated_at=now,
        started_at=now,
        last_message_preview="",
    )
    with get_session_factory().begin() as session:
        session.add(conversation)
        session.flush()
        result = _conversation_from_model(conversation)
    return result


def get_owned_conversation(conversation_id: str, user_id: str) -> dict[str, Any] | None:
    """同时匹配会话与所有者；不存在或归属不符返回 None。

    参数：
        conversation_id：目标会话主键。
        user_id：请求用户主键，作为归属约束。
    """
    with get_session_factory()() as session:
        conversation = session.scalar(
            select(Conversation)
            .options(selectinload(Conversation.assigned_staff))
            .where(Conversation.id == conversation_id, Conversation.user_id == user_id)
        )
        return _conversation_from_model(conversation) if conversation else None


def list_owned_messages(
    conversation_id: str, user_id: str
) -> tuple[bool, list[dict[str, Any]]]:
    """在同一 Session 验证归属并按时间读取消息，返回是否可访问及消息列表。

    参数：
        conversation_id：待读取消息的会话主键。
        user_id：必须拥有该会话的用户主键。
    """
    with get_session_factory()() as session:
        conversation_exists = session.scalar(
            select(Conversation.id).where(
                Conversation.id == conversation_id, Conversation.user_id == user_id
            )
        )
        if conversation_exists is None:
            return False, []
        messages = session.scalars(
            select(Message)
            .join(Conversation, Conversation.id == Message.conversation_id)
            .where(Conversation.id == conversation_id, Conversation.user_id == user_id)
            .order_by(Message.created_at.asc(), Message.id.asc())
        ).all()
        return True, [_message_from_model(item) for item in messages]


class MessagePairNotFound(LookupError):
    """发送消息时，会话不存在或不归当前用户所有。"""


class EmptyMessageError(ValueError):
    """待发送的用户正文没有可用字符。"""


class MessagePairConflict(ValueError):
    """会话状态、生成状态或幂等键不允许本次发送。"""


@dataclass(frozen=True)
class MessagePair:
    """原子创建/重试后的结果；完整重试用 replay_content 重放已有回答。"""
    user_message_id: str
    assistant_message_id: str
    should_generate: bool = True
    replay_content: str = ""
    replay_citations: list[dict[str, Any]] | None = None


def create_message_pair(
    conversation_id: str,
    user_id: str,
    content: str,
    client_message_id: str | None,
) -> MessagePair:
    """原子保存用户消息和流式助手行，并实现 clientMessageId 幂等重试。

    对会话行加锁，使同一会话并发发送时先后串行；首次请求在同一事务中插入用户
    消息和助手 streaming 行。助手行复用相同 client_message_id，以便重试查回原回答。
    已完成请求只重放原答案；失败或断流记录可重新生成，但不会再插入用户消息。

    参数：
        conversation_id：需要锁定并保存消息的会话主键。
        user_id：会话所有者主键，随会话 ID 一同验证。
        content：本轮用户原文；去除首尾空白后，重试内容必须与原记录一致。
        client_message_id：可选的客户端幂等键，同一轮用户和助手消息共用。

    返回消息对及是否生成。归属缺失、空消息、状态或重试冲突分别抛出
    MessagePairNotFound、EmptyMessageError、MessagePairConflict；已提交用户消息缺少助手记录时抛出 RuntimeError。
    """
    now = utc_now_naive()
    with get_session_factory().begin() as session:
        conversation = session.scalar(
            select(Conversation)
            .where(Conversation.id == conversation_id, Conversation.user_id == user_id)
            .with_for_update()
        )
        if conversation is None:
            raise MessagePairNotFound("会话不存在")
        # 先核对归属，跨用户访问和会话不存在统一返回 HTTP 404。
        content = content.strip()
        if not content:
            raise EmptyMessageError("消息内容不能为空")
        if client_message_id:
            # 同一个客户端键必须对应同一段内容，否则拒绝覆盖已有用户消息。
            existing_user = session.scalar(
                select(Message).where(
                    Message.conversation_id == conversation_id,
                    Message.sender_role == "user",
                    Message.client_message_id == client_message_id,
                )
            )
            if existing_user:
                if existing_user.content != content:
                    raise MessagePairConflict("clientMessageId 已用于另一条消息，请刷新会话后重试")
                assistant = session.scalar(
                    select(Message).where(
                        Message.conversation_id == conversation_id,
                        Message.sender_role == "assistant",
                        Message.client_message_id == client_message_id,
                    )
                )
                if assistant is None:
                    raise RuntimeError("已提交的消息没有对应的回答记录")
                if assistant.status == "complete":
                    return MessagePair(
                        existing_user.id, assistant.id, should_generate=False,
                        replay_content=assistant.content,
                        replay_citations=assistant.citations or [],
                    )
                if assistant.status == "streaming":
                    raise MessagePairConflict("这条消息仍在生成回答，请稍后刷新会话")
                # 失败回答只有仍属于最新一轮用户输入时才能重生成；否则图会把后续
                # 用户消息当作当前问法，却把问题池记录绑定到这条旧重试键。
                later_user = session.scalar(
                    select(Message.id).where(
                        Message.conversation_id == conversation_id,
                        Message.sender_role == "user",
                        _following(existing_user, Message),
                    ).limit(1)
                )
                if later_user is not None:
                    raise MessagePairConflict("这条消息之后已有后续消息，不能重新生成旧回答")
                if conversation.status != "bot":
                    raise MessagePairConflict("此会话已转人工，不能重新生成智能客服回答")
                other_stream = session.scalar(
                    select(Message.id).where(
                        Message.conversation_id == conversation_id,
                        Message.sender_role == "assistant",
                        Message.status == "streaming",
                        Message.id != assistant.id,
                    ).limit(1)
                )
                if other_stream:
                    raise MessagePairConflict("当前会话正在生成回答，请稍后再发送")
                assistant.content = ""
                assistant.citations = []
                assistant.workflow_state = None
                assistant.status = "streaming"
                assistant.created_at = now + timedelta(microseconds=1)
                conversation.updated_at = assistant.created_at
                conversation.last_message_preview = content[:120]
                return MessagePair(existing_user.id, assistant.id)

        if conversation.status != "bot":
            raise MessagePairConflict("此会话当前不能发送智能客服消息")

        active_stream = session.scalar(
            select(Message.id)
            .where(
                Message.conversation_id == conversation_id,
                Message.sender_role == "assistant",
                Message.status == "streaming",
            )
            .limit(1)
        )
        if active_stream:
            raise MessagePairConflict("当前会话正在生成回答，请稍后再发送")

        user_message_id = str(uuid4())
        assistant_message_id = str(uuid4())
        # 前后相差 1 微秒，避免 UUID 排序导致同一时刻助手行排在用户行前面。
        user_message = Message(
            id=user_message_id,
            conversation_id=conversation_id,
            sender_role="user",
            content=content,
            client_message_id=client_message_id,
            status="complete",
            created_at=now,
        )
        assistant_message = Message(
            id=assistant_message_id,
            conversation_id=conversation_id,
            sender_role="assistant",
            content="",
            client_message_id=client_message_id,
            status="streaming",
            created_at=now + timedelta(microseconds=1),
        )
        session.add_all([user_message, assistant_message])
        conversation.subject = content[:200] if conversation.subject == "新建会话" else conversation.subject
        conversation.updated_at = assistant_message.created_at
        conversation.last_message_preview = content[:120]
        session.flush()
        return MessagePair(user_message_id, assistant_message_id)


def recent_messages(
    conversation_id: str, user_id: str, excluded_message_id: str
) -> list[dict[str, Any]]:
    """按归属加载最近上下文，关闭 Session 后再交给 LangGraph/模型调用。

    同时限制历史条数、单条消息长度和总字符数；本轮未完成的助手占位行会被排除。

    参数：
        conversation_id：上下文所在会话主键。
        user_id：会话所有者主键，用于 SQL 归属限制。
        excluded_message_id：本轮助手占位消息主键，不进入模型上下文。
    """
    with get_session_factory()() as session:
        rows = session.execute(
            select(Message.sender_role, Message.content, Message.workflow_state)
            .join(Conversation, Conversation.id == Message.conversation_id)
            .where(
                Conversation.id == conversation_id,
                Conversation.user_id == user_id,
                Message.id != excluded_message_id,
                Message.status != "streaming",
            )
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(settings.max_history_messages)
        ).all()

    selected: list[dict[str, Any]] = []
    remaining_chars = settings.max_context_chars
    for role, content, workflow_state in rows:
        if remaining_chars <= 0:
            break
        text = content[: min(settings.max_message_chars, remaining_chars)]
        if text:
            selected.append({"role": role, "content": text,
                             "workflow_state": workflow_state if role == "assistant" else None})
            remaining_chars -= len(text)
    return list(reversed(selected))


def _preceding(message: Message, candidate: Message):
    """构造候选位于基准消息之前的 SQL 条件，按微秒时间及主键比较。

    参数：
        message：提供比较时间与主键的基准消息。
        candidate：提供待比较列的消息实体或 ORM 类。
    """
    return or_(
        candidate.created_at < message.created_at,
        and_(candidate.created_at == message.created_at, candidate.id < message.id),
    )


def _following(message: Message, candidate: Message):
    """构造候选位于基准消息之后的 SQL 条件。

    参数：
        message：提供比较时间与主键的基准消息。
        candidate：提供待比较列的消息实体或 ORM 类。
    """
    return or_(
        candidate.created_at > message.created_at,
        and_(candidate.created_at == message.created_at, candidate.id > message.id),
    )


def _source_user_for_assistant(session: Session, assistant: Message) -> Message | None:
    """按重试键或紧邻顺序寻找用户消息，不跨越人工、系统消息；未配对返回 None。

    参数：
        session：用于查询配对与边界消息的当前数据库会话。
        assistant：需要追溯用户输入的助手消息实体。
    """
    if assistant.client_message_id:
        matched = session.scalar(select(Message).where(
            Message.conversation_id == assistant.conversation_id,
            Message.sender_role == "user",
            Message.client_message_id == assistant.client_message_id,
            _preceding(assistant, Message),
        ))
        if matched is None:
            # 已带客户端键却找不到对应用户行时不能拿另一轮用户消息冒充。
            return None
        crossed = session.scalar(select(Message.id).where(
            Message.conversation_id == assistant.conversation_id,
            Message.sender_role.in_(("staff", "system")),
            _following(matched, Message),
            _preceding(assistant, Message),
        ).limit(1))
        return None if crossed is not None else matched
    previous = session.scalar(select(Message).where(
        Message.conversation_id == assistant.conversation_id,
        _preceding(assistant, Message),
    ).order_by(Message.created_at.desc(), Message.id.desc()).limit(1))
    return previous if previous is not None and previous.sender_role == "user" else None


def submit_message_feedback(
    conversation_id: str, user_id: str, message_id: str,
    rating: Literal["satisfied", "unsatisfied"],
) -> dict[str, str]:
    """锁定所属会话和已完成回答，幂等提交首次评价；负反馈复制当次检索快照。

    参数：
        conversation_id：评价所属会话主键。
        user_id：必须拥有该会话的用户主键。
        message_id：被评价的已完成助手消息主键。
        rating：满意或未解决的评价值，已有评价不允许更改。

    返回评价字典；归属或消息缺失抛出 LookupError，状态、配对或评价冲突抛出
    ValueError。评价与低置信度问题记录在同一事务提交。
    """
    with get_session_factory().begin() as session:
        conversation = session.scalar(select(Conversation).where(
            Conversation.id == conversation_id, Conversation.user_id == user_id,
        ).with_for_update())
        if conversation is None:
            raise LookupError("会话不存在")
        message = session.scalar(select(Message).where(
            Message.id == message_id,
            Message.conversation_id == conversation_id,
        ).with_for_update())
        if message is None:
            raise LookupError("消息不存在")
        if message.sender_role != "assistant" or message.status != "complete":
            raise ValueError("只能评价已完成的智能客服回答")
        if message.feedback is not None:
            if message.feedback != rating:
                raise ValueError("这条回答已评价，不能修改")
            return {"rating": rating}
        source = _source_user_for_assistant(session, message)
        if source is None:
            raise ValueError("该回答没有可关联的用户消息")
        message.feedback = rating
        if rating == "unsatisfied":
            # 回答完成时已按单诉求冻结召回；负反馈只复制，不能重新检索充作历史证据。
            snapshots = message.retrieval_snapshots
            entries = snapshots if snapshots else ([{
                "original_question": source.content,
                "retrieval_query": None,
                "retrieval_status": "not_searched",
                "retrieval_snapshot": [],
            }] if snapshots is not None else [{
                "original_question": source.content,
                "retrieval_query": None,
                "retrieval_status": None,
                "retrieval_snapshot": None,
            }])
            session.add_all(LowConfidenceQuestion(
                conversation_id=conversation_id,
                source_user_message_id=source.id,
                source_assistant_message_id=message.id,
                original_question=item["original_question"],
                entrypoint="user_feedback_unresolved",
                reason="用户反馈回答未解决问题",
                retrieval_snapshot=item["retrieval_snapshot"],
                retrieval_status=item["retrieval_status"],
                retrieval_query=item["retrieval_query"],
            ) for item in entries)
        return {"rating": rating}


def finish_assistant_message(
    message_id: str,
    conversation_id: str,
    user_id: str,
    content: str,
    status: MessageStatus,
    *,
    citations: list[dict[str, Any]] | None = None,
    low_confidence: list[dict[str, Any]] | None = None,
    retrieval_snapshots: list[dict[str, Any]] | None = None,
    handoff: bool = False,
    workflow_state: dict[str, Any] | None = None,
) -> bool:
    """锁定所属会话后保存流式回答终态，并原子保存问题池记录及可选转人工事件。

    参数：
        message_id：需要结束的助手消息主键。
        conversation_id：助手消息所属会话主键。
        user_id：会话所有者主键，查询时一并验证。
        content：本次最终保存的回答正文，可为中断时已有内容。
        status：本次要保存的消息状态。
        citations：回答引用的知识块快照；空值保存为空列表。
        low_confidence：回答完成时写入问题池的逐诉求记录，包含原问、入口和原因。
        retrieval_snapshots：生成时冻结的逐诉求检索证据，可为空以区分历史无证据。
        handoff：完成回答且会话仍为 bot 时，是否转为 waiting 并追加系统消息。
        workflow_state：仅服务端读取的跨轮业务阶段数据。

    返回本次是否转人工；已非 streaming 时不覆盖终态并返回 False。
    归属缺失抛出 LookupError；问题池无法关联用户消息时抛出 ValueError 并回滚。
    """
    now = utc_now_naive()
    with get_session_factory().begin() as session:
        conversation = session.scalar(select(Conversation).where(
            Conversation.id == conversation_id, Conversation.user_id == user_id).with_for_update())
        if conversation is None:
            raise LookupError("会话不存在")
        message = session.scalar(
            select(Message)
            .join(Conversation, Conversation.id == Message.conversation_id)
            .where(
                Message.id == message_id,
                Message.conversation_id == conversation_id,
                Message.sender_role == "assistant",
                Conversation.user_id == user_id,
            )
        )
        if message is None:
            raise LookupError("会话不存在")
        # Graph 保存完成答案后，SSE 取消收尾可能稍后尝试写 stopped；终态只能由
        # create_message_pair 的显式重试重置，收尾写入不能覆盖已经落库的结果。
        if message.status != "streaming":
            return False
        message.content = content
        message.citations = citations or []
        message.retrieval_snapshots = retrieval_snapshots
        message.workflow_state = workflow_state
        message.status = status
        conversation.updated_at = now
        conversation.last_message_preview = content[:120]
        changed = status == "complete" and handoff and conversation.status == "bot"
        if changed:
            conversation.status = "waiting"
            session.add(Message(conversation_id=conversation_id, sender_role="system",
                                content="已进入人工客服队列，请稍候。", status="complete",
                                created_at=now + timedelta(microseconds=1)))
            conversation.updated_at = now + timedelta(microseconds=1)
            conversation.last_message_preview = "已进入人工客服队列，请稍候。"
        if low_confidence and status == "complete":
            source = _source_user_for_assistant(session, message)
            if source is None:
                raise ValueError("该回答没有可关联的用户消息")
            session.add_all([
                LowConfidenceQuestion(
                    conversation_id=conversation_id,
                    source_user_message_id=source.id,
                    source_assistant_message_id=message.id,
                    original_question=item["original_question"],
                    entrypoint=item["entrypoint"],
                    reason=item["reason"],
                    retrieval_snapshot=item.get("retrieval_snapshot"),
                    retrieval_status=item.get("retrieval_status"),
                    retrieval_query=item.get("retrieval_query"),
                    created_at=now,
                )
                for item in low_confidence
            ])
        return changed
