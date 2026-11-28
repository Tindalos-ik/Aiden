"""旁路分类服务契约测试；所有持久化边界用受控替身，不连接业务数据库。"""
from __future__ import annotations

import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.persistence.mysql import topic_classification as repo
from app.services.topic_classification import batch
from app.services.topic_classification.data import HUMAN_REVIEWED, SYNTHETIC_EXPERIMENT, input_hash
from app.services.topic_classification.taxonomy import LABEL_IDS, TAXONOMY_VERSION


class TopicClassificationBatchTests(unittest.TestCase):
    """验证批量推理授权、快照检查、导出脱敏及仓储一致性。"""

    def predictor(self, data_mode=HUMAN_REVIEWED):
        """创建单条不确定预测的模型替身，并声明与数据模式对应的评价来源。

        参数：
            data_mode：模型元数据声明的数据模式，默认采用人工审核数据模式。
        """
        predictor = Mock(
            model_version="fixture-real-version",
            taxonomy_version=TAXONOMY_VERSION,
            metadata={"data_mode": data_mode, "evaluation_source": (
                "synthetic_model_prelabels" if data_mode == SYNTHETIC_EXPERIMENT else "human_confirmed"
            )},
        )
        predictor.predict_batch.return_value = [{
            "scores": dict.fromkeys(LABEL_IDS, 0.1),
            "predicted_labels": [], "status": "uncertain",
        }]
        return predictor

    def source(self, source_id):
        """返回带有原问题摘要和固定时间的仓储来源记录。

        参数：
            source_id：本条来源记录的标识，用于检查读取、回调及写入对应关系。
        """
        return {"source_id": source_id, "raw_question": "商品坏了",
                "input_hash": input_hash("商品坏了"), "created_at": datetime(2026, 1, 1)}

    def test_default_batch_rejects_experiment_before_reading_or_writing(self):
        """验证默认人工模式在任何读取、预测及写入之前拒绝合成实验模型。"""
        predictor = self.predictor(SYNTHETIC_EXPERIMENT)
        with patch.object(batch.repo, "list_source_batch") as read, patch.object(batch.repo, "persist_prediction") as persist:
            with self.assertRaisesRegex(ValueError, "explicit matching authorization"):
                batch.run_batch(artifact_dir="fixture", predictor=predictor)
        read.assert_not_called()
        predictor.predict_batch.assert_not_called()
        persist.assert_not_called()

    def test_explicit_experiment_propagates_to_loader_and_results(self):
        """验证显式合成授权传入模型加载器，并随结果输出且保留真实模型版本。"""
        predictor = self.predictor(SYNTHETIC_EXPERIMENT)
        with patch.object(batch, "EncoderPredictor", return_value=predictor) as load, patch.object(batch.repo, "list_source_batch", return_value=[self.source("one")]), patch.object(batch.repo, "persist_prediction", return_value="persisted") as persist:
            result = batch.run_batch(artifact_dir="fixture", data_mode=SYNTHETIC_EXPERIMENT, limit=1)
        load.assert_called_once_with("fixture", device="cpu", data_mode=SYNTHETIC_EXPERIMENT)
        self.assertEqual(result[0]["data_mode"], SYNTHETIC_EXPERIMENT)
        self.assertEqual(result[0]["evaluation_source"], "synthetic_model_prelabels")
        self.assertEqual(persist.call_args.kwargs["model_version"], predictor.model_version)
        self.assertEqual(persist.call_args.kwargs["taxonomy_version"], TAXONOMY_VERSION)

    def test_snapshot_checked_before_every_inference_and_changed_content_blocks(self):
        """验证每次推理前检查快照，后续内容变更阻止第二批推理并保留首批结果。"""
        predictor = self.predictor()
        guard = Mock(side_effect=[None, ValueError("artifact changed after job acceptance")])
        outcomes = []
        with patch.object(batch.repo, "list_source_batch", side_effect=[[self.source("one")], [self.source("two")]]), patch.object(batch.repo, "persist_prediction", return_value="unchanged") as persist:
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                batch.run_batch(
                    artifact_dir="fixture", predictor=predictor, limit=2, batch_size=1,
                    before_inference=guard, on_outcome=lambda row, cursor: outcomes.append(row),
                )
        self.assertEqual(guard.call_count, 2)
        predictor.predict_batch.assert_called_once_with(["商品坏了"])
        persist.assert_called_once()
        self.assertEqual(outcomes[0]["persistence_outcome"], "unchanged")
        self.assertEqual(outcomes[0]["evaluation_source"], "human_confirmed")

    def test_first_snapshot_failure_never_predicts_or_persists(self):
        """验证首次快照检查失败时既不预测也不持久化。"""
        predictor = self.predictor()
        guard = Mock(side_effect=ValueError("dataset changed after job acceptance"))
        with patch.object(batch.repo, "list_source_batch", return_value=[self.source("one")]), patch.object(batch.repo, "persist_prediction") as persist:
            with self.assertRaisesRegex(ValueError, "dataset changed"):
                batch.run_batch(artifact_dir="fixture", predictor=predictor, before_inference=guard)
        predictor.predict_batch.assert_not_called()
        persist.assert_not_called()

    def test_cli_batch_stays_human_reviewed_and_has_no_experiment_override(self):
        """验证命令行批处理固定使用人工审核模式，且不提供合成实验绕过参数。"""
        from scripts.topic_classifier import main
        with patch.object(batch, "run_batch", return_value=[]) as run, patch("builtins.print"):
            self.assertEqual(main(["batch", "--artifact-dir", "fixture"]), 0)
        self.assertEqual(run.call_args.kwargs["data_mode"], HUMAN_REVIEWED)
        with patch.object(batch, "run_batch") as run, patch("sys.stderr"):
            with self.assertRaises(SystemExit) as error:
                main(["batch", "--artifact-dir", "fixture", "--synthetic-experiment"])
        self.assertEqual(error.exception.code, 2)
        run.assert_not_called()

    def test_export_redacts_original_question_for_external_annotation(self):
        """验证外部标注导出内容移除订单号，并且不携带原始问题字段。"""
        question = "订单号 SO123456 怎么改收件人？"
        source = {
            "source_id": "src-1", "raw_question": question,
            "input_hash": input_hash(question), "created_at": datetime(2026, 10, 1),
            "conversation_id": "conv-1", "user_message_id": "msg-1",
            "user_message_created_at": datetime(2026, 10, 1), "matched_review_id": "review-1",
        }
        with patch.object(batch.repo, "list_source_batch", return_value=[source]):
            result = batch.export_source_batch(limit=1)
        self.assertNotIn("SO123456", result[0]["text"])
        self.assertNotIn("raw_question", result[0])

    def test_stale_source_refuses_prediction_write(self):
        """验证来源原问题已变化时返回过期来源状态，且不执行预测写入。"""
        source = SimpleNamespace(original_question="变更后的来源")

        class Session:
            """返回已变化来源并记录 SQL 写入次数的事务替身。"""
            def __init__(self):
                """初始化写入计数，供断言验证过期来源未触发 SQL 执行。"""
                self.writes = 0

            def __enter__(self):
                """进入事务上下文并返回当前会话替身。"""
                return self

            def __exit__(self, *_args):
                """退出上下文且不吞掉异常。

                参数：
                    _args：上下文管理协议传入的异常类型、异常对象及回溯。
                """
                return False

            def get(self, _model, _source_id, **_kwargs):
                """返回固定的已变化来源，不读取真实数据库。

                参数：
                    _model：仓储要求读取的模型类型，本替身不区分。
                    _source_id：仓储传入的来源主键，本替身不筛选。
                    _kwargs：主键查询的附加选项，本替身不处理。
                """
                return source

            def execute(self, _statement):
                """记录一次写入尝试，不执行 SQL。

                参数：
                    _statement：仓储准备执行的语句，只用于触发计数。
                """
                self.writes += 1

        class Factory:
            """提供返回固定事务会话的工厂替身。"""
            def __init__(self, session):
                """保存事务会话。

                参数：
                    session：用于来源校验及记录写入次数的会话替身。
                """
                self.session = session

            def begin(self):
                """返回预设会话作为事务上下文。"""
                return self.session

        scores = {label: 0.0 for label in LABEL_IDS}
        scores["order_change"] = 0.8
        session = Session()
        with patch.object(repo, "get_session_factory", return_value=Factory(session)):
            outcome = repo.persist_prediction(
                source_id="src-1", input_hash_value=input_hash("原问法"), scores=scores,
                predicted_labels=["order_change"], status="predicted",
                model_version="artifact-1", taxonomy_version=TAXONOMY_VERSION,
            )
        self.assertEqual(outcome, "stale_source")
        self.assertEqual(session.writes, 0)
    def test_statistics_exclude_stale_hash_and_taxonomy_and_separate_scope_counts(self):
        """验证统计剔除过期摘要及旧分类体系预测，并区分来源、合并审核及累计次数。"""
        questions = {"a": "换收件人", "b": "查发票", "c": "物流到哪"}
        sources = [
            SimpleNamespace(id=key, original_question=question, matched_review_id="review-1" if key != "c" else "review-2")
            for key, question in questions.items()
        ]
        predictions = [
            SimpleNamespace(
                id="a", original_question=questions["a"], input_hash=input_hash(questions["a"]),
                scores={}, predicted_labels=["order_change"], status="predicted",
                taxonomy_version=TAXONOMY_VERSION,
            ),
            SimpleNamespace(
                id="b", original_question=questions["b"], input_hash=input_hash("changed"),
                scores={}, predicted_labels=["invoice"], status="predicted",
                taxonomy_version=TAXONOMY_VERSION,
            ),
            SimpleNamespace(
                id="c", original_question=questions["c"], input_hash=input_hash(questions["c"]),
                scores={}, predicted_labels=["logistics"], status="predicted",
                taxonomy_version="old-taxonomy",
            ),
        ]
        humans = [
            SimpleNamespace(
                source_id="a", input_hash=input_hash(questions["a"]),
                labels=["order_change"], status="confirmed",
            ),
            SimpleNamespace(
                source_id="b", input_hash=input_hash("changed"),
                labels=["invoice"], status="confirmed",
            ),
            SimpleNamespace(
                source_id="c", input_hash=input_hash(questions["c"]),
                labels=[], status="uncertain",
            ),
        ]

        class Result:
            """模拟仓储查询结果，保留预设记录顺序。"""
            def __init__(self, rows):
                """保存本次查询结果记录。

                参数：
                    rows：该次查询应该返回的来源、预测或人工审核列表。
                """
                self.rows = rows

            def all(self):
                """返回构造时保存的全部记录。"""
                return self.rows

        class Session:
            """按查询顺序提供来源、预测、人工记录及独立的历史累计次数。"""
            def __init__(self):
                """初始化三个查询结果的迭代器，不连接数据库。"""
                self.results = iter([sources, predictions, humans])

            def __enter__(self):
                """返回当前会话供查询上下文使用。"""
                return self

            def __exit__(self, *_args):
                """退出查询上下文，不抑制异常。

                参数：
                    _args：上下文退出时的异常类型、异常对象及回溯。
                """
                return False

            def execute(self, _statement):
                """按执行顺序取下一组预设记录并包装成查询结果。

                参数：
                    _statement：仓储传入的查询语句，本替身仅依据调用顺序响应。
                """
                return Result(next(self.results))

            def scalar(self, _statement):
                """返回固定的关联审核历史累计次数。

                参数：
                    _statement：累计计数查询语句，本替身不执行。
                """
                return 9

        session = Session()
        with patch.object(repo, "get_session_factory", return_value=lambda: session):
            result = repo.statistics(model_version="artifact-1")

        self.assertEqual(result["source_unique_count"], 3)
        self.assertEqual(result["review_unique_count"], 2)
        self.assertEqual(result["linked_reviews_lifetime_occurrence_count"], 9)
        self.assertEqual(result["model"]["source_count"], 1)
        self.assertEqual(result["model"]["unclassified_count"], 2)
        self.assertEqual(result["model"]["status_counts"]["unclassified"], 2)
        self.assertEqual(result["human"]["source_count"], 2)
        self.assertEqual(result["human"]["unreviewed_count"], 1)
        self.assertEqual(result["merged_review_label_counts"]["model"]["order_change"], 1)
        self.assertEqual(result["merged_review_label_counts"]["human"]["order_change"], 1)

    def test_human_update_records_real_label_transition(self):
        """验证更新人工标签时保存新值，并在审计记录中保留真实的前后标签及状态。"""
        question = "怎么开票"
        source = SimpleNamespace(original_question=question)
        staff = SimpleNamespace(role="staff")
        review = SimpleNamespace(
            id="human-1", labels=["quality"], status="confirmed",
            note="old", reviewed_by_id="staff-old",
        )

        class Session:
            """提供员工、来源和既有审核记录，并捕获新增审计对象。"""
            def __init__(self):
                """初始化新增对象列表，供断言检查生成的审计记录。"""
                self.added = []

            def __enter__(self):
                """返回当前事务会话替身。"""
                return self

            def __exit__(self, *_args):
                """退出事务上下文，允许异常继续传播。

                参数：
                    _args：上下文协议提供的异常类型、异常对象及回溯。
                """
                return False

            def get(self, model, _id, **_kwargs):
                """根据模型类型返回员工或来源对象。

                参数：
                    model：待查询的模型类型，User 对应员工，其余查询对应来源。
                    _id：仓储提供的主键，本替身不筛选。
                    _kwargs：查询附加选项，本替身不处理。
                """
                if model is repo.User:
                    return staff
                return source

            def scalar(self, _statement):
                """返回已有人工审核对象，供真实仓储更新。

                参数：
                    _statement：查找审核记录的 SQL 语句，本替身不执行。
                """
                return review

            def add(self, row):
                """捕获需要新增的审计对象。

                参数：
                    row：真实仓储创建并加入会话的审计记录。
                """
                self.added.append(row)

        class Factory:
            """为人工审核更新提供固定事务上下文。"""
            def __init__(self, session):
                """保存人工审核会话。

                参数：
                    session：返回员工、来源、审核并收集审计对象的会话替身。
                """
                self.session = session

            def begin(self):
                """返回预设事务会话。"""
                return self.session

        session = Session()
        with patch.object(repo, "get_session_factory", return_value=Factory(session)):
            result = repo.record_human_review(
                source_id="src-1", input_hash_value=input_hash(question), staff_id="staff-new",
                labels=["invoice"], status="confirmed", note="checked",
            )
        self.assertEqual(review.labels, ["invoice"])
        self.assertEqual(review.status, "confirmed")
        self.assertEqual(review.note, "checked")
        self.assertEqual(review.reviewed_by_id, "staff-new")
        self.assertEqual(result["status"], "confirmed")
        self.assertEqual(len(session.added), 1)
        self.assertEqual(session.added[0].previous_labels, ["quality"])
        self.assertEqual(session.added[0].previous_status, "confirmed")
        self.assertEqual(session.added[0].labels, ["invoice"])
        self.assertEqual(session.added[0].status, "confirmed")
        self.assertEqual(session.added[0].staff_id, "staff-new")
