"""真实本地分类器的有限批量入口与脱敏来源导出。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from app.persistence.mysql import topic_classification as repo
from .data import HUMAN_REVIEWED, prepare_input, require_data_mode
from .model import EncoderPredictor
from .taxonomy import TAXONOMY_VERSION


def _iso(value: datetime | None) -> str | None:
    """将可空时间转换为 ISO 格式字符串。

    参数：
        value：来源记录中的时间值，为空时返回 None。
    """
    return value.isoformat() if value is not None else None


def export_source_batch(
    *, start_at: datetime | None = None, end_at: datetime | None = None,
    after: tuple[datetime, str] | None = None, limit: int = 100,
) -> list[dict[str, Any]]:
    """限量导出主题专用脱敏原话和来源关系，不导出原始个人信息。

    参数：
        start_at：来源创建时间范围的起点，空值表示不设起点。
        end_at：来源创建时间范围的终点，空值表示不设终点。
        after：上页末尾的创建时间与来源标识游标。
        limit：持久化层单次读取的最大条数。
    """
    return [
        {
            "source_id": row["source_id"],
            "text": prepare_input(row["raw_question"]),
            "input_hash": row["input_hash"],
            "created_at": _iso(row["created_at"]),
            "conversation_id": row["conversation_id"],
            "user_message_id": row["user_message_id"],
            "user_message_created_at": _iso(row["user_message_created_at"]),
            "matched_review_id": row["matched_review_id"],
        }
        for row in repo.list_source_batch(
            start_at=start_at, end_at=end_at, after=after, limit=limit,
        )
    ]


def _run_with_predictor(
    predictor, *, start_at: datetime | None, end_at: datetime | None,
    after: tuple[datetime, str] | None, limit: int, batch_size: int,
    on_outcome: Callable[[dict[str, Any], dict[str, str]], None] | None = None,
    on_stage: Callable[[str], None] | None = None,
    data_mode: str = HUMAN_REVIEWED,
    before_inference: Callable[[], None] | None = None,
) -> list[dict[str, Any]]:
    """分页读取来源、分批推理并逐条持久化，返回含落库结果的预测记录。

    参数：
        predictor：具备版本声明和批量预测能力的已加载分类器。
        start_at：来源创建时间筛选起点。
        end_at：来源创建时间筛选终点。
        after：续读使用的时间与来源标识游标。
        limit：本次最多处理的来源数，范围为一至五千。
        batch_size：每页读取并预测的条数，范围为一至五百。
        on_outcome：每条落库后接收结果及来源游标的可选回调。
        on_stage：接收读取、推理或持久化阶段名称的可选回调。
        data_mode：调用方显式授权的数据模式。
        before_inference：每批模型调用前执行的可选回调。

    读取会话在推理前关闭；预测数量或版本不符时抛出 ValueError。
    """
    metadata = getattr(predictor, 'metadata', {})
    require_data_mode(metadata, data_mode)
    if not 1 <= limit <= 5000:
        raise ValueError("limit must be between 1 and 5000")
    if not 1 <= batch_size <= 500:
        raise ValueError("batch_size must be between 1 and 500")
    if predictor.taxonomy_version != TAXONOMY_VERSION:
        raise ValueError("predictor taxonomy version mismatch")
    if not predictor.model_version:
        raise ValueError("predictor model version is missing")

    output = []
    cursor = after
    while len(output) < limit:
        page_size = min(batch_size, limit - len(output))
        # 持久化层已在返回普通数据行之前关闭短读取Session。
        if on_stage is not None:
            on_stage("source_read")
        rows = repo.list_source_batch(
            start_at=start_at, end_at=end_at, after=cursor, limit=page_size,
        )
        if not rows:
            break
        if on_stage is not None:
            on_stage("inference")
        if before_inference is not None:
            before_inference()
        predictions = predictor.predict_batch([row["raw_question"] for row in rows])
        if len(predictions) != len(rows):
            raise ValueError("predictor returned a mismatched batch length")
        for source, prediction in zip(rows, predictions, strict=True):
            if on_stage is not None:
                on_stage("persistence")
            persistence_outcome = repo.persist_prediction(
                source_id=source["source_id"], input_hash_value=source["input_hash"],
                scores=prediction["scores"], predicted_labels=prediction["predicted_labels"],
                status=prediction["status"], model_version=predictor.model_version,
                taxonomy_version=predictor.taxonomy_version,
            )
            output.append({
                "source_id": source["source_id"],
                "input_hash": source["input_hash"],
                "scores": prediction["scores"],
                "predicted_labels": prediction["predicted_labels"],
                "status": prediction["status"],
                "model_version": predictor.model_version,
                "taxonomy_version": predictor.taxonomy_version,
                "data_mode": data_mode,
                "evaluation_source": metadata.get("evaluation_source", "human_confirmed"),
                "persistence_outcome": persistence_outcome,
            })
            if on_outcome is not None:
                on_outcome(output[-1], {"created_at": source["created_at"].isoformat(),
                                       "source_id": source["source_id"]})
        last = rows[-1]
        # 按时间戳和来源ID续读，避免分页期间新增来源导致偏移漂移。
        cursor = (last["created_at"], last["source_id"])
    return output


def run_batch(
    *, artifact_dir: str | Path, device: str = "cpu",
    start_at: datetime | None = None, end_at: datetime | None = None,
    after: tuple[datetime, str] | None = None, limit: int = 100,
    batch_size: int = 32,
    on_outcome: Callable[[dict[str, Any], dict[str, str]], None] | None = None,
    expected_model_version: str | None = None,
    on_stage: Callable[[str], None] | None = None,
    predictor: EncoderPredictor | None = None,
    data_mode: str = HUMAN_REVIEWED,
    before_inference: Callable[[], None] | None = None,
) -> list[dict[str, Any]]:
    """加载真实本地产物或复用已校验编码器，检查版本后执行有限批量分类。

    参数：
        artifact_dir：编码器产物所在目录。
        device：新加载编码器使用的计算设备。
        start_at：来源创建时间筛选起点。
        end_at：来源创建时间筛选终点。
        after：续读使用的创建时间与来源标识游标。
        limit：本次最多处理的来源条数。
        batch_size：每批读取及推理条数。
        on_outcome：逐条持久化完成后接收结果和游标的回调。
        expected_model_version：接单时确认的模型版本，用于阻止执行前产物变化。
        on_stage：接收当前处理阶段名称的回调。
        predictor：可复用的已加载编码器，避免重复驻留显存。
        data_mode：显式授权的数据模式。
        before_inference：每批推理前执行的回调。

    返回预测及持久化结果列表。
    """
    if predictor is None:
        predictor = EncoderPredictor(artifact_dir, device=device, data_mode=data_mode)
    if expected_model_version is not None and predictor.model_version != expected_model_version:
        raise ValueError("artifact changed after job acceptance")
    return _run_with_predictor(
        predictor, start_at=start_at, end_at=end_at, after=after,
        limit=limit, batch_size=batch_size, on_outcome=on_outcome, on_stage=on_stage,
        data_mode=data_mode, before_inference=before_inference,
    )


def statistics(*, model_version: str, start_at: datetime | None = None,
                end_at: datetime | None = None) -> dict[str, Any]:
    """查询指定模型及来源时间范围的分类统计。

    参数：
        model_version：需要汇总的模型版本。
        start_at：来源创建时间筛选起点。
        end_at：来源创建时间筛选终点。
    """
    return repo.statistics(model_version=model_version, start_at=start_at, end_at=end_at)


def record_human_review(
    *, source_id: str, input_hash: str, staff_id: str, labels: list[str],
    status: str, note: str | None = None,
) -> dict[str, Any]:
    """转交显式人工操作的最终标签和审计信息，不自动伪造人工身份。

    参数：
        source_id：被复核问题的来源标识。
        input_hash：复核时看到的输入指纹，用于防止复核过期内容。
        staff_id：执行复核的员工标识。
        labels：人工确认的主题标签列表。
        status：人工确认的分类状态。
        note：可选的复核说明。

    返回持久化层记录的人工复核结果。
    """
    return repo.record_human_review(
        source_id=source_id, input_hash_value=input_hash, staff_id=staff_id,
        labels=labels, status=status, note=note,
    )
