"""待审队列的短事务读写；模型与向量服务一律在这些事务之外运行。"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
from uuid import uuid4

from sqlalchemy import and_, case, func, or_, select
from sqlalchemy.orm import Session

from .database import get_engine, get_session_factory
from .models import FAQ, KnowledgeChunk, LowConfidenceQuestion, ReviewQueue, utc_now_naive


class ReviewConflict(ValueError):
    """人工审核状态、并发归并版本或输入发生冲突。"""


def _row(row: ReviewQueue) -> dict[str, Any]:
    """返回审核与入库状态的普通字典，不暴露同步租约令牌。

    参数：
        row：需要序列化的待审问题实体。
    """
    return {
        "id": row.id, "normalized_question": row.normalized_question,
        "example_answer": row.example_answer, "occurrence_count": row.occurrence_count,
        "review_status": row.review_status, "approved_answer": row.approved_answer,
        "category": row.category, "review_note": row.review_note,
        "rejection_reason": row.rejection_reason, "ingestion_status": row.ingestion_status,
        "ingestion_error": row.ingestion_error, "faq_id": row.faq_id,
        "reviewed_by_id": row.reviewed_by_id, "reviewed_at": row.reviewed_at,
        "created_at": row.created_at, "updated_at": row.updated_at,
    }


ISSUE_TYPES = ("knowledge_gap", "retrieval_miss", "policy_gap", "service_failure", "unclassified")


def _original_scope(start_at: datetime | None, end_at: datetime | None) -> list:
    """构造原始事件创建时间的左闭右开范围，不按归并或审核时间过滤。

    参数：
        start_at：包含在内的原始记录创建时间下界，None 不限制。
        end_at：不包含在内的原始记录创建时间上界，None 不限制。
    """
    predicates = []
    if start_at is not None:
        predicates.append(LowConfidenceQuestion.created_at >= start_at)
    if end_at is not None:
        predicates.append(LowConfidenceQuestion.created_at < end_at)
    return predicates


def _original_counts(start_at: datetime | None = None, end_at: datetime | None = None):
    """构造按归并问题汇总原始次数、去重反馈次数与问题证据的 SQL 子查询。

    参数：
        start_at：原始事件创建时间下界，包含该时刻。
        end_at：原始事件创建时间上界，不包含该时刻。
    """
    original = LowConfidenceQuestion
    feedback_key = case(
        (original.entrypoint == "user_feedback_unresolved",
         func.coalesce(original.source_assistant_message_id, original.id)),
        else_=None,
    )
    return select(
        original.matched_review_id.label("review_id"),
        func.count().label("original_count"),
        func.count(func.distinct(feedback_key)).label("feedback_count"),
        func.max(case((and_(original.entrypoint == "retrieval_low_confidence",
                            original.retrieval_status == "searched"), 1), else_=0)).label("knowledge_gap"),
        func.max(case((original.entrypoint == "refund_policy_unavailable", 1), else_=0)).label("policy_gap"),
        func.max(case((original.retrieval_status == "error", 1), else_=0)).label("service_failure"),
    ).where(*_original_scope(start_at, end_at)).group_by(original.matched_review_id).subquery()


def _issue_predicates(counts) -> dict:
    """按人工驳回原因和原始证据构造可并存的问题类型条件。

    参数：
        counts：包含范围内原始次数和知识、政策、服务异常标志的聚合子查询。
    """
    # 低分/空召回只是疑似知识缺口，绝不替代人工“已有知识未召回”结论。
    miss = ReviewQueue.rejection_reason == "existing_knowledge_not_retrieved"
    knowledge = and_(func.coalesce(counts.c.knowledge_gap, 0) == 1,
                     func.coalesce(ReviewQueue.rejection_reason, "") != "existing_knowledge_not_retrieved")
    policy = func.coalesce(counts.c.policy_gap, 0) == 1
    failure = func.coalesce(counts.c.service_failure, 0) == 1
    return {"knowledge_gap": knowledge, "retrieval_miss": miss, "policy_gap": policy,
            "service_failure": failure,
            "unclassified": and_(func.coalesce(ReviewQueue.rejection_reason, "") !=
                                "existing_knowledge_not_retrieved",
                                func.coalesce(counts.c.knowledge_gap, 0) == 0,
                                func.coalesce(counts.c.policy_gap, 0) == 0,
                                func.coalesce(counts.c.service_failure, 0) == 0)}


def _operational_row(result) -> dict[str, Any]:
    """组合审核行、范围内计数和问题类型标志，返回运营列表字典。

    参数：
        result：查询结果元组，依次包含审核实体、原始次数、反馈次数及 ISSUE_TYPES 对应标志。
    """
    row, original_count, feedback_count, *flags = result
    return {**_row(row), "scoped_occurrence_count": original_count,
            "scoped_feedback_count": feedback_count,
            "issue_types": [name for name, flag in zip(ISSUE_TYPES, flags) if flag]}


def list_reviews(status: str, limit: int, offset: int, *, sort: str = "recent",
                 category: str | None = None, uncategorized: bool = False,
                 start_at: datetime | None = None, end_at: datetime | None = None,
                 issue_type: str | None = None) -> dict[str, Any]:
    """列表和统计共用过滤集合；统计不随分页变化，反馈按助手消息去重。

    原始问题数只包含列表中归并问题关联的范围内记录，不混入未归并原话。
    热度沿用全生命周期 occurrence_count；范围内频次单独返回，避免混淆口径。
    分类可多标签，仅代表可见证据，不表示补库后已复问验证或政策已修复。

    参数：
        status：审核状态过滤值；all 不限制状态。
        limit：单页结果数，直接交给 SQL LIMIT。
        offset：分页跳过的记录数。
        sort：heat 优先按全生命周期频次倒序，其余按创建时间倒序。
        category：可选的精确分类过滤值。
        uncategorized：是否仅保留分类为空值或空字符串的记录，可与分类条件叠加。
        start_at：原始事件创建时间下界，包含该时刻。
        end_at：原始事件创建时间上界，不包含该时刻。
        issue_type：可选 ISSUE_TYPES 类型，根据可见证据过滤。
    """
    counts = _original_counts(start_at, end_at)
    issues = _issue_predicates(counts)
    predicates = []
    if status != "all":
        predicates.append(ReviewQueue.review_status == status)
    if category is not None:
        predicates.append(ReviewQueue.category == category)
    if uncategorized:
        predicates.append(or_(ReviewQueue.category.is_(None), ReviewQueue.category == ""))
    if start_at is not None or end_at is not None:
        predicates.append(func.coalesce(counts.c.original_count, 0) > 0)
    if issue_type is not None:
        predicates.append(issues[issue_type])
    base = select(ReviewQueue).outerjoin(counts, counts.c.review_id == ReviewQueue.id).where(*predicates)
    selected = base.with_only_columns(ReviewQueue.id).subquery()
    with get_session_factory()() as session:
        summary = session.execute(base.with_only_columns(
            func.count(ReviewQueue.id),
            func.coalesce(func.sum(counts.c.original_count), 0),
            *[func.sum(case((ReviewQueue.review_status == value, 1), else_=0))
              for value in ("pending", "approved", "rejected")],
            *[func.sum(case((ReviewQueue.ingestion_status == value, 1), else_=0))
              for value in ("not_started", "pending", "ready", "manual_review", "failed")],
            *[func.sum(case((issues[value], 1), else_=0)) for value in ISSUE_TYPES],
        )).one()
        feedback_count = session.scalar(select(func.count(func.distinct(func.coalesce(
            LowConfidenceQuestion.source_assistant_message_id, LowConfidenceQuestion.id,
        )))).where(
            LowConfidenceQuestion.matched_review_id.in_(select(selected.c.id)),
            LowConfidenceQuestion.entrypoint == "user_feedback_unresolved",
            *_original_scope(start_at, end_at),
        )) or 0
        order = [ReviewQueue.created_at.desc(), ReviewQueue.id.desc()]
        if sort == "heat":
            order.insert(0, ReviewQueue.occurrence_count.desc())
        results = session.execute(base.with_only_columns(
            ReviewQueue, func.coalesce(counts.c.original_count, 0),
            func.coalesce(counts.c.feedback_count, 0),
            *[case((issues[value], True), else_=False) for value in ISSUE_TYPES],
        ).order_by(*order).limit(limit).offset(offset)).all()
        # MySQL SUM 返回 Decimal；显式转整型，避免 FastAPI 将统计数序列化成字符串。
        summary = tuple(int(value or 0) for value in summary)
        categories = list(session.scalars(select(ReviewQueue.category).distinct().order_by(ReviewQueue.category)))
        statistics = {
            "merged_question_count": summary[0], "original_question_count": summary[1],
            "feedback_count": feedback_count,
            "review_status_counts": dict(zip(("pending", "approved", "rejected"),
                                           (value or 0 for value in summary[2:5]))),
            "ingestion_status_counts": dict(zip(("not_started", "pending", "ready", "manual_review", "failed"),
                                              (value or 0 for value in summary[5:10]))),
            "issue_type_counts": dict(zip(ISSUE_TYPES, (value or 0 for value in summary[10:]))),
        }
        return {"items": [_operational_row(result) for result in results], "total": summary[0],
                "statistics": statistics, "categories": categories}


def review_detail(review_id: str) -> dict[str, Any]:
    """返回单个待审问题、全生命周期统计及按时间排序的原始证据。

    参数：
        review_id：待审问题主键；不存在时抛出 LookupError。
    """
    with get_session_factory()() as session:
        row = session.get(ReviewQueue, review_id)
        if row is None:
            raise LookupError("待审问题不存在")
        originals = session.scalars(select(LowConfidenceQuestion).where(
            LowConfidenceQuestion.matched_review_id == review_id,
        ).order_by(LowConfidenceQuestion.created_at, LowConfidenceQuestion.id)).all()
        counts = _original_counts()
        issues = _issue_predicates(counts)
        operational = session.execute(select(
            ReviewQueue, func.coalesce(counts.c.original_count, 0),
            func.coalesce(counts.c.feedback_count, 0),
            *[case((issues[value], True), else_=False) for value in ISSUE_TYPES],
        ).outerjoin(counts, counts.c.review_id == ReviewQueue.id).where(ReviewQueue.id == review_id)).one()
        return {**_operational_row(operational), "originals": [{
            "id": original.id, "raw_question": original.original_question,
            "created_at": original.created_at, "source": original.entrypoint,
            "reason": original.reason, "retrieval_snapshot": original.retrieval_snapshot,
            "retrieval_status": original.retrieval_status,
            "retrieval_query": original.retrieval_query,
            "processing_error": original.processing_error,
        } for original in originals]}


def pending_originals(batch_size: int = 30, after: tuple[Any, str] | None = None) -> list[tuple[Any, str, str]]:
    """按稳定时间和主键顺序读取未归并原话，返回时间、主键、原问元组列表。

    参数：
        batch_size：本批最多读取条数。
        after：上一批末尾的创建时间与主键游标，不包含该记录；None 从头开始。
    """
    with get_session_factory()() as session:
        stmt = select(LowConfidenceQuestion.created_at, LowConfidenceQuestion.id,
                      LowConfidenceQuestion.original_question).where(
            LowConfidenceQuestion.matched_review_id.is_(None),
        )
        if after is not None:
            stmt = stmt.where(
                (LowConfidenceQuestion.created_at > after[0])
                | ((LowConfidenceQuestion.created_at == after[0]) & (LowConfidenceQuestion.id > after[1]))
            )
        return list(session.execute(stmt.order_by(
            LowConfidenceQuestion.created_at, LowConfidenceQuestion.id,
        ).limit(batch_size)).all())


def record_processing_error(original_id: str, reason: str) -> None:
    """短事务保存尚未归并原话的处理错误；不存在或已归并时不操作。

    参数：
        original_id：处理失败的原始问题主键。
        reason：失败说明，仅保存前 255 字符。
    """
    with get_session_factory().begin() as session:
        row = session.get(LowConfidenceQuestion, original_id)
        if row is not None and row.matched_review_id is None:
            row.processing_error = reason[:255]


def pending_candidates() -> list[tuple[str, str]]:
    """返回待审候选轻量字段；调用方只向模型提供有限个重排候选。"""
    with get_session_factory()() as session:
        return list(session.execute(select(ReviewQueue.id, ReviewQueue.normalized_question).where(
            ReviewQueue.review_status == "pending",
        ).order_by(ReviewQueue.id)).all())


def merge_original(original_id: str, question: str, answer: str,
                   candidate_id: str | None, observed: list[tuple[str, str]]) -> str:
    """持连接级命名锁和行锁完成归并，候选变化时由调用方在事务外重做模型判断。

    参数：
        original_id：需要归并的原始问题主键。
        question：创建新待审问题时使用的规范化问法。
        answer：创建新待审问题时使用的示例答案。
        candidate_id：选中的 pending 问题主键；None 表示创建新问题。
        observed：模型判断前观察到的完整候选主键与问法列表，须与锁内当前列表一致。

    返回 already、changed、created 或 merged。命名锁获取失败抛出 ReviewConflict，
    原话不存在抛出 LookupError。固定连接直到提交后释放锁，未提交事务先回滚再释放。
    """
    with get_engine().connect() as connection:
        acquired = connection.scalar(select(func.get_lock("aiden-review-merge", 10)))
        connection.commit()
        if acquired != 1:
            raise ReviewConflict("归并锁暂时不可用，请重试")
        try:
            # Session 绑定固定连接，commit 后也不会把持有命名锁的连接还给连接池。
            with Session(bind=connection, autoflush=False, expire_on_commit=False) as session:
                original = session.scalar(select(LowConfidenceQuestion).where(
                    LowConfidenceQuestion.id == original_id,
                ).with_for_update())
                if original is None:
                    raise LookupError("原始问题不存在")
                if original.matched_review_id is not None:
                    return "already"
                current = list(session.execute(select(ReviewQueue.id, ReviewQueue.normalized_question).where(
                    ReviewQueue.review_status == "pending",
                ).order_by(ReviewQueue.id).with_for_update()).all())
                if current != observed:
                    return "changed"
                if candidate_id is None:
                    review = ReviewQueue(normalized_question=question, example_answer=answer, occurrence_count=1)
                    session.add(review)
                    session.flush()
                    original.matched_review_id = review.id
                    outcome = "created"
                else:
                    review = session.get(ReviewQueue, candidate_id)
                    if review is None or review.review_status != "pending":
                        return "changed"
                    review.occurrence_count += 1
                    original.matched_review_id = candidate_id
                    outcome = "merged"
                original.processing_error = None
                session.commit()
                return outcome
        finally:
            if connection.in_transaction():
                connection.rollback()
            connection.scalar(select(func.release_lock("aiden-review-merge")))
            connection.commit()


def approve(review_id: str, staff_id: str, answer: str, category: str | None,
            note: str | None) -> dict[str, Any]:
    """锁定审核行并原子创建启用 FAQ，标记 approved 和待同步；相同重试复用原 FAQ。

    参数：
        review_id：需要通过审核的待审问题主键。
        staff_id：记录审核人的员工主键，身份由调用方校验。
        answer：审核通过的正式答案，重试时须与已保存内容一致。
        category：正式 FAQ 分类，可为空。
        note：审核备注，可为空。

    返回审核字典；缺失抛出 LookupError，已驳回或重试内容变化抛出 ReviewConflict。
    """
    with get_session_factory().begin() as session:
        row = session.scalar(select(ReviewQueue).where(ReviewQueue.id == review_id).with_for_update())
        if row is None:
            raise LookupError("待审问题不存在")
        if row.review_status == "approved":
            if (row.approved_answer, row.category, row.review_note) != (answer, category, note):
                raise ReviewConflict("问题已经通过审核，不能修改已入库答案")
            return _row(row)
        if row.review_status != "pending":
            raise ReviewConflict("已驳回的问题不能通过审核")
        faq = FAQ(question=row.normalized_question, answer=answer, category=category, is_active=True)
        session.add(faq)
        session.flush()
        row.faq_id = faq.id
        row.approved_answer = answer
        row.category = category
        row.review_note = note
        row.review_status = "approved"
        row.reviewed_by_id = staff_id
        row.reviewed_at = utc_now_naive()
        row.ingestion_status = "pending"
        session.flush()
        return _row(row)


def reject(review_id: str, staff_id: str, reason: str, note: str | None) -> dict[str, Any]:
    """锁定 pending 行后驳回；相同原因与备注的已驳回重试返回原记录。

    参数：
        review_id：需要驳回的待审问题主键。
        staff_id：记录审核人的员工主键。
        reason：人工确认的驳回原因标识。
        note：可选审核备注。

    返回审核字典；缺失抛出 LookupError，其他已审核情形抛出 ReviewConflict。
    """
    with get_session_factory().begin() as session:
        row = session.scalar(select(ReviewQueue).where(ReviewQueue.id == review_id).with_for_update())
        if row is None:
            raise LookupError("待审问题不存在")
        if row.review_status == "rejected" and (row.rejection_reason, row.review_note) == (reason, note):
            return _row(row)
        if row.review_status != "pending":
            raise ReviewConflict("该问题已审核，不能重复驳回")
        row.review_status = "rejected"
        row.rejection_reason = reason
        row.review_note = note
        row.reviewed_by_id = staff_id
        row.reviewed_at = utc_now_naive()
        session.flush()
        return _row(row)


def claim_sync(review_id: str) -> tuple[str, dict[str, str | None]] | None:
    """锁行认领十分钟同步租约，返回租约令牌与关联 FAQ 普通字段。

    参数：
        review_id：已通过审核且关联 FAQ 的待审问题主键。

    已 ready 或租约未到期时返回 None。资源缺失抛出 LookupError，
    审核状态或 FAQ 关联异常抛出 ReviewConflict；模型与向量同步在事务外完成。
    """
    with get_session_factory().begin() as session:
        row = session.scalar(select(ReviewQueue).where(ReviewQueue.id == review_id).with_for_update())
        if row is None:
            raise LookupError("待审问题不存在")
        if row.review_status != "approved" or row.faq_id is None:
            raise ReviewConflict("只有已通过审核的问题可同步")
        if row.ingestion_status == "ready":
            return None
        now = utc_now_naive()
        if row.sync_token and row.sync_started_at and now - row.sync_started_at < timedelta(minutes=10):
            return None
        faq = session.get(FAQ, row.faq_id)
        if faq is None:
            raise ReviewConflict("已关联的 FAQ 不存在")
        row.sync_token = str(uuid4())
        row.sync_started_at = now
        row.ingestion_status = "pending"
        row.ingestion_error = None
        return row.sync_token, {"id": faq.id, "question": faq.question,
                                "answer": faq.answer, "category": faq.category}


def sync_result(review_id: str, token: str, status: str, error: str | None = None) -> None:
    """仅在租约令牌仍属于本次同步时写回结果并释放租约，过期调用不操作。

    参数：
        review_id：需要回填同步结果的审核记录主键。
        token：claim_sync 返回的同步归属令牌。
        status：同步后的 ingestion_status，由调用方确定。
        error：可选的同步错误说明，原样保存。
    """
    with get_session_factory().begin() as session:
        row = session.scalar(select(ReviewQueue).where(ReviewQueue.id == review_id).with_for_update())
        if row is None or row.sync_token != token:
            return
        row.ingestion_status = status
        row.ingestion_error = error
        row.sync_token = None
        row.sync_started_at = None


def faq_vector_status(faq_id: str) -> str:
    """只根据 FAQ 未作废块的实际向量状态报告 ready、manual_review 或 pending。

    参数：
        faq_id：正式 FAQ 主键，查询来源标识为 faq 加冒号再加该主键。
    """
    with get_session_factory()() as session:
        statuses = list(session.scalars(select(KnowledgeChunk.vector_status).where(
            KnowledgeChunk.source_type == "faq", KnowledgeChunk.source_id == f"faq:{faq_id}",
            KnowledgeChunk.vector_status != "superseded",
        )))
    if not statuses:
        return "pending"
    if "need_manual_review" in statuses:
        return "manual_review"
    return "ready" if all(status == "vectorized" for status in statuses) else "pending"
