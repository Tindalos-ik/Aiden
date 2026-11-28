"""主题分类旁路数据的短事务存取。模型推理始终在 Session 外执行。"""
from __future__ import annotations

from datetime import datetime
import math
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.dialects.mysql import insert

from app.persistence.mysql.database import get_session_factory
from app.persistence.mysql.models import (
    LowConfidenceQuestion,
    Message,
    ReviewQueue,
    TopicClassificationHumanAudit,
    TopicClassificationHumanReview,
    TopicClassificationPrediction,
    User,
    utc_now_naive,
)
from app.services.topic_classification.data import input_hash
from app.services.topic_classification.taxonomy import LABEL_IDS, TAXONOMY_VERSION, validate_labels


HUMAN_STATUSES = frozenset({"confirmed", "uncertain", "insufficient_context"})


def _scope(start_at: datetime | None, end_at: datetime | None):
    """构造来源创建时间的左闭右开 SQL 范围。

    参数：
        start_at：包含该时刻的时间下界；None 不限制。
        end_at：不包含该时刻的时间上界；None 不限制。
    """
    filters = []
    if start_at is not None:
        filters.append(LowConfidenceQuestion.created_at >= start_at)
    if end_at is not None:
        filters.append(LowConfidenceQuestion.created_at < end_at)
    return filters


def list_source_batch(
    *, start_at: datetime | None = None, end_at: datetime | None = None,
    after: tuple[datetime, str] | None = None, limit: int = 100,
) -> list[dict[str, Any]]:
    """按创建时间与主键游标读取原始来源，返回原问及用于绑定脱敏输入的摘要。

    参数：
        start_at：来源创建时间下界，包含该时刻。
        end_at：来源创建时间上界，不包含该时刻。
        after：上一批末尾创建时间与主键组成的排他游标，None 从头读取。
        limit：本批条数，须在 1 至 1000 之间，否则抛出 ValueError。

    不读取归并问题 normalized_question；输入摘要按主题分类模块规则生成。
    """
    if not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000")
    predicates = _scope(start_at, end_at)
    if after is not None:
        predicates.append(
            (LowConfidenceQuestion.created_at > after[0])
            | ((LowConfidenceQuestion.created_at == after[0]) & (LowConfidenceQuestion.id > after[1]))
        )
    stmt = (
        select(
            LowConfidenceQuestion.id,
            LowConfidenceQuestion.original_question,
            LowConfidenceQuestion.created_at,
            LowConfidenceQuestion.conversation_id,
            LowConfidenceQuestion.source_user_message_id,
            LowConfidenceQuestion.matched_review_id,
            Message.created_at.label("user_message_created_at"),
        )
        .outerjoin(Message, Message.id == LowConfidenceQuestion.source_user_message_id)
        .where(*predicates)
        .order_by(LowConfidenceQuestion.created_at, LowConfidenceQuestion.id)
        .limit(limit)
    )
    with get_session_factory()() as session:
        rows = session.execute(stmt).all()
    return [
        {
            "source_id": row.id,
            "raw_question": row.original_question,
            "input_hash": input_hash(row.original_question),
            "created_at": row.created_at,
            "conversation_id": row.conversation_id,
            "user_message_id": row.source_user_message_id,
            "user_message_created_at": row.user_message_created_at,
            "matched_review_id": row.matched_review_id,
        }
        for row in rows
    ]


def persist_prediction(
    *, source_id: str, input_hash_value: str, scores: dict[str, float],
    predicted_labels: list[str], status: str, model_version: str, taxonomy_version: str,
) -> str:
    """核对锁定来源的当前输入摘要，以来源、输入和模型版本幂等保存预测。

    参数：
        source_id：原始低置信度问题主键。
        input_hash_value：推理时输入摘要，须与来源当前摘要一致。
        scores：完整 LABEL_IDS 到概率的映射，各值须为 0 至 1 的有限数。
        predicted_labels：预测标签列表，须通过当前分类体系校验。
        status：predicted 或 uncertain；uncertain 必须且只能对应空标签。
        model_version：产生预测的模型版本，用于唯一键和统计隔离。
        taxonomy_version：分类体系版本，须等于当前 TAXONOMY_VERSION。

    返回 persisted 或 stale_source；参数不符抛出 ValueError。核验与幂等写入在同一事务。
    """
    labels = validate_labels(predicted_labels)
    if status not in {"predicted", "uncertain"}:
        raise ValueError("invalid prediction status")
    if (status == "uncertain") != (not labels):
        raise ValueError("uncertain predictions must have empty labels")
    if set(scores) != set(LABEL_IDS) or any(
        not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1
        for score in scores.values()
    ):
        raise ValueError("scores must be finite probabilities for the complete taxonomy")
    if taxonomy_version != TAXONOMY_VERSION:
        raise ValueError("prediction taxonomy does not match the current taxonomy")
    with get_session_factory().begin() as session:
        source = session.get(LowConfidenceQuestion, source_id, with_for_update=True)
        if source is None or input_hash(source.original_question) != input_hash_value:
            return "stale_source"
        now = utc_now_naive()
        stmt = insert(TopicClassificationPrediction).values(
            id=str(uuid4()), source_id=source_id, input_hash=input_hash_value,
            scores=scores, predicted_labels=labels, status=status,
            model_version=model_version, taxonomy_version=taxonomy_version,
            created_at=now, updated_at=now,
        ).on_duplicate_key_update(
            scores=scores, predicted_labels=labels, status=status,
            taxonomy_version=taxonomy_version, updated_at=now,
        )
        session.execute(stmt)
        return "persisted"


def _current_predictions(session, *, model_version: str, start_at, end_at):
    """读取指定版本且输入摘要、分类体系均仍有效的预测。

    参数：
        session：调用方管理的只读数据库会话。
        model_version：仅保留该模型版本的预测。
        start_at：来源创建时间下界，包含该时刻。
        end_at：来源创建时间上界，不包含该时刻。
    """
    rows = session.execute(
        select(
            LowConfidenceQuestion.id,
            LowConfidenceQuestion.original_question,
            TopicClassificationPrediction.input_hash,
            TopicClassificationPrediction.scores,
            TopicClassificationPrediction.predicted_labels,
            TopicClassificationPrediction.status,
            TopicClassificationPrediction.taxonomy_version,
        )
        .join(TopicClassificationPrediction, TopicClassificationPrediction.source_id == LowConfidenceQuestion.id)
        .where(
            TopicClassificationPrediction.model_version == model_version,
            *_scope(start_at, end_at),
        )
        .order_by(LowConfidenceQuestion.created_at, LowConfidenceQuestion.id)
    ).all()
    return [
        row for row in rows
        if row.taxonomy_version == TAXONOMY_VERSION
        and input_hash(row.original_question) == row.input_hash
    ]


def statistics(*, model_version: str, start_at: datetime | None = None,
                end_at: datetime | None = None) -> dict[str, Any]:
    """分别统计当前来源、有效模型预测、人审和归并问题的多标签数量。

    参数：
        model_version：统计所用预测模型版本。
        start_at：来源创建时间下界，包含该时刻；None 不限制。
        end_at：来源创建时间上界，不包含该时刻；None 不限制。

    人审独立于模型版本。归并标签按问题去重，关联问题热度保留全生命周期口径。
    """
    with get_session_factory()() as session:
        sources = session.execute(
            select(
                LowConfidenceQuestion.id,
                LowConfidenceQuestion.original_question,
                LowConfidenceQuestion.matched_review_id,
            ).where(*_scope(start_at, end_at))
        ).all()
        current_predictions = _current_predictions(
            session, model_version=model_version, start_at=start_at, end_at=end_at,
        )
        human_rows = session.execute(
            select(
                TopicClassificationHumanReview.source_id,
                TopicClassificationHumanReview.input_hash,
                TopicClassificationHumanReview.labels,
                TopicClassificationHumanReview.status,
            )
            .join(LowConfidenceQuestion, LowConfidenceQuestion.id == TopicClassificationHumanReview.source_id)
            .where(*_scope(start_at, end_at))
        ).all()
        current_hashes = {row.id: input_hash(row.original_question) for row in sources}
        current_human = [
            row for row in human_rows
            if current_hashes.get(row.source_id) == row.input_hash
        ]
        review_ids = {row.matched_review_id for row in sources if row.matched_review_id is not None}
        lifetime_occurrence_count = session.scalar(
            select(func.coalesce(func.sum(ReviewQueue.occurrence_count), 0)).where(ReviewQueue.id.in_(review_ids))
        ) if review_ids else 0

    source_count = len(sources)
    prediction_count = len(current_predictions)
    human_count = len(current_human)

    def tally(rows):
        """汇总记录状态与多标签次数，同一记录可同时计入多个标签。

        参数：
            rows：当前有效的模型预测或人工审核结果行列表。
        """
        label_counts = {label: 0 for label in LABEL_IDS}
        statuses: dict[str, int] = {}
        for row in rows:
            statuses[row.status] = statuses.get(row.status, 0) + 1
            labels = row.predicted_labels if hasattr(row, "predicted_labels") else row.labels
            for label in labels:
                label_counts[label] += 1
        return {"source_count": len(rows), "status_counts": statuses, "label_counts": label_counts}

    model_counts = tally(current_predictions)
    model_counts["scope_source_count"] = source_count
    model_counts["unclassified_count"] = source_count - prediction_count
    model_counts["status_counts"]["unclassified"] = source_count - prediction_count
    human_counts = tally(current_human)
    human_counts["scope_source_count"] = source_count
    human_counts["unreviewed_count"] = source_count - human_count
    human_counts["status_counts"]["unreviewed"] = source_count - human_count

    source_reviews = {row.id: row.matched_review_id for row in sources if row.matched_review_id is not None}

    def merged_label_counts(rows, label_field):
        """按归并问题合并来源标签，再统计每个标签覆盖的问题数。

        参数：
            rows：需要汇总的当前有效模型或人工结果行。
            label_field：行中存放标签列表的属性名。
        """
        labels_by_review: dict[str, set[str]] = {}
        for row in rows:
            source_id = row.source_id if hasattr(row, "source_id") else row.id
            review_id = source_reviews.get(source_id)
            if review_id is not None:
                labels_by_review.setdefault(review_id, set()).update(getattr(row, label_field))
        return {
            label: sum(label in labels for labels in labels_by_review.values())
            for label in LABEL_IDS
        }

    return {
        "model_version": model_version,
        "taxonomy_version": TAXONOMY_VERSION,
        "source_unique_count": source_count,
        "review_unique_count": len(review_ids),
        "linked_reviews_lifetime_occurrence_count": int(lifetime_occurrence_count),
        "model": model_counts,
        "human": human_counts,
        "merged_review_label_counts": {
            "model": merged_label_counts(current_predictions, "predicted_labels"),
            "human": merged_label_counts(current_human, "labels"),
        },
    }


def record_human_review(
    *, source_id: str, input_hash_value: str, staff_id: str, labels: list[str],
    status: str, note: str | None = None,
) -> dict[str, Any]:
    """在同一事务核验员工与当前输入，锁定人审记录并追加前后值审计。

    参数：
        source_id：被标注的原始问题主键。
        input_hash_value：人工查看时的输入摘要，来源变化后不允许提交。
        staff_id：实际操作员工主键，须存在且角色为 staff。
        labels：人工标签列表，confirmed 必须非空，其余状态必须为空。
        status：confirmed、uncertain 或 insufficient_context。
        note：可选人工审核备注，随审核与审计记录保存。

    返回最终标注字段；来源或员工缺失抛出 LookupError，状态或输入冲突抛出 ValueError。
    """
    labels = validate_labels(labels)
    if status not in HUMAN_STATUSES:
        raise ValueError("invalid human review status")
    if status == "confirmed" and not labels:
        raise ValueError("confirmed review requires at least one label")
    if status != "confirmed" and labels:
        raise ValueError("uncertain/insufficient_context reviews must have empty labels")
    with get_session_factory().begin() as session:
        staff = session.get(User, staff_id)
        if staff is None or staff.role != "staff":
            raise LookupError("staff account not found")
        source = session.get(LowConfidenceQuestion, source_id, with_for_update=True)
        if source is None:
            raise LookupError("source not found")
        if input_hash(source.original_question) != input_hash_value:
            raise ValueError("source input changed; export its current hash before review")
        review = session.scalar(select(TopicClassificationHumanReview).where(
            TopicClassificationHumanReview.source_id == source_id,
            TopicClassificationHumanReview.input_hash == input_hash_value,
        ).with_for_update())
        previous_labels = review.labels if review is not None else None
        previous_status = review.status if review is not None else None
        if review is None:
            review = TopicClassificationHumanReview(
                source_id=source_id, input_hash=input_hash_value,
                labels=labels, status=status, note=note, reviewed_by_id=staff_id,
            )
            session.add(review)
            session.flush()
        else:
            review.labels = labels
            review.status = status
            review.note = note
            review.reviewed_by_id = staff_id
        session.add(TopicClassificationHumanAudit(
            human_review_id=review.id, staff_id=staff_id,
            previous_labels=previous_labels, previous_status=previous_status,
            labels=labels, status=status, note=note,
        ))
        return {"source_id": source_id, "input_hash": input_hash_value,
                "labels": labels, "status": status, "reviewed_by_id": staff_id}

def readiness() -> dict:
    """只读检查实际表与消费者所需列，不修改数据库结构。"""
    from sqlalchemy import inspect
    tables = (LowConfidenceQuestion, Message, ReviewQueue, TopicClassificationPrediction,
              TopicClassificationHumanReview, TopicClassificationHumanAudit)
    with get_session_factory()() as session:
        inspector = inspect(session.connection())
        missing_tables, missing_columns = [], {}
        for model in tables:
            name = model.__tablename__
            if not inspector.has_table(name):
                missing_tables.append(name)
                continue
            actual = {c["name"] for c in inspector.get_columns(name)}
            missing = sorted(set(model.__table__.columns.keys()) - actual)
            if missing:
                missing_columns[name] = missing
    return {"ready": not missing_tables and not missing_columns,
            "missing_tables": missing_tables, "missing_columns": missing_columns}


def model_versions() -> list[str]:
    """只读返回预测表出现过的模型版本，去重后按字符串升序排列。"""
    with get_session_factory()() as session:
        return sorted(session.scalars(select(TopicClassificationPrediction.model_version).distinct()).all())


def result_rows(*, model_version=None, start_at=None, end_at=None, source_id=None,
                topic=None, status=None, current_prediction=None, has_human=None) -> list[dict]:
    """返回脱敏来源及当前、最新历史结果；旧输入或旧分类体系不能冒充当前预测。

    参数：
        model_version：可选模型版本过滤值，空值读取所有版本。
        start_at：来源创建时间下界，包含该时刻。
        end_at：来源创建时间上界，不包含该时刻。
        source_id：可选的原始问题主键精确过滤值。
        topic：可选当前模型预测标签过滤值，不匹配历史预测。
        status：可选当前预测状态；无当前预测按 unclassified 判断。
        current_prediction：可选布尔值，过滤是否存在当前有效预测。
        has_human：可选布尔值，过滤是否存在匹配当前输入的人工审核。
    """
    from app.services.topic_classification.data import prepare_input
    predicates = _scope(start_at, end_at)
    if source_id is not None:
        predicates.append(LowConfidenceQuestion.id == source_id)
    with get_session_factory()() as session:
        sources = session.scalars(select(LowConfidenceQuestion).where(*predicates)
                                  .order_by(LowConfidenceQuestion.created_at.desc(), LowConfidenceQuestion.id.desc())).all()
        ids = [s.id for s in sources]
        predictions = session.scalars(select(TopicClassificationPrediction).where(
            TopicClassificationPrediction.source_id.in_(ids),
            *([TopicClassificationPrediction.model_version == model_version] if model_version else [])
        ).order_by(TopicClassificationPrediction.updated_at.desc(), TopicClassificationPrediction.id.desc())).all()
        humans = session.scalars(select(TopicClassificationHumanReview).where(
            TopicClassificationHumanReview.source_id.in_(ids)
        ).order_by(TopicClassificationHumanReview.updated_at.desc(), TopicClassificationHumanReview.id.desc())).all()
        session.expunge_all()
    predictions_by_source, humans_by_source = {}, {}
    for prediction in predictions:
        predictions_by_source.setdefault(prediction.source_id, []).append(prediction)
    for human in humans:
        humans_by_source.setdefault(human.source_id, []).append(human)
    output = []
    for source in sources:
        digest = input_hash(source.original_question)
        def pack(row, human=False):
            """抽取单条历史结果字段，并按当前来源摘要判定有效性。

            参数：
                row：模型预测或人工审核实体。
                human：是否按人工审核字段序列化；人工结果不校验分类体系版本。
            """
            fields = ("id", "input_hash", "labels", "status", "reviewed_by_id", "created_at", "updated_at") if human else (
                "id", "input_hash", "scores", "predicted_labels", "status", "model_version", "taxonomy_version", "created_at", "updated_at")
            value = {k: getattr(row, k) for k in fields}
            value["current"] = row.input_hash == digest and (human or row.taxonomy_version == TAXONOMY_VERSION)
            return value
        ps = [pack(p) for p in predictions_by_source.get(source.id, [])]
        hs = [pack(h, True) for h in humans_by_source.get(source.id, [])]
        cp = next((p for p in ps if p["current"]), None)
        ch = next((h for h in hs if h["current"]), None)
        if topic is not None and (cp is None or topic not in cp["predicted_labels"]):
            continue
        if status is not None and status != (cp["status"] if cp else "unclassified"):
            continue
        if current_prediction is not None and current_prediction != (cp is not None):
            continue
        if has_human is not None and has_human != (ch is not None):
            continue
        output.append({"source_id": source.id, "question": prepare_input(source.original_question),
                       "input_hash": digest, "created_at": source.created_at,
                       "conversation_id": source.conversation_id, "user_message_id": source.source_user_message_id,
                       "matched_review_id": source.matched_review_id,
                       "current_prediction": cp, "latest_prediction": ps[0] if ps else None,
                       "human_current": ch, "human_latest": hs[0] if hs else None})
    return output
