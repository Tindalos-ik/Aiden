"""验证分类控制台的诊断脱敏、结果筛选、快照、报告与任务读写；仅消费端边界夹具，不代表真实模型质量、业务写入或会话验收。"""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
from app.services.topic_classification import console, batch
from app.services.topic_classification.data import prepare_dataset, fingerprint, INPUT_VERSION
from app.services.topic_classification.evaluation import evaluate
from app.services.topic_classification.taxonomy import LABEL_IDS, TAXONOMY_VERSION, load_taxonomy
from app.services.rag.runtime_control import MiningRuntimeControl, AlreadyRunningError

class FixturePredictor:
    """为控制台和评估提供固定低分、不确定结果的预测器替身。"""
    model_version = 'a' * 64
    taxonomy_version = TAXONOMY_VERSION
    def predict_batch(self, texts):
        """为每条输入返回全标签低分及空预测标签，保持输入顺序。

        参数：
            texts：待预测文本序列，只用于确定返回结果数量。
        """
        return [{'scores': dict.fromkeys(LABEL_IDS, 0.1), 'predicted_labels': [], 'status': 'uncertain'} for _ in texts]

def fixture_dataset():
    """创建四类人工确认样本，通过首次校验取得摘要后补齐语义审核并返回数据集。"""
    texts = ['商品坏了', '想开电子发票', '何时补货', '忘记登录密码']
    labels = ['quality', 'invoice', 'stock', 'account']
    rows = [{'id': str(i), 'original_question': text, 'source_refs': [{'conversation_id': str(i)}],
             'privacy_confirmed': True, 'privacy_reviewer': 'fixture', 'taxonomy_version': TAXONOMY_VERSION,
             'input_version': INPUT_VERSION, 'labels': [labels[i]], 'classification_status': 'predicted',
             'annotation_status': 'human_confirmed', 'annotation_revision': 'fixture', 'annotator': 'fixture',
             'annotation_method': 'fixture', 'annotation_audit': [], 'data_version': 'fixture-only'} for i, text in enumerate(texts)]
    try:
        prepare_dataset(rows, semantic_review={})
    except ValueError as exc:
        digest = str(exc).split('dataset_hash=')[1]
    return prepare_dataset(rows, semantic_review={'dataset_hash': digest, 'confirmed': True, 'reviewer': 'fixture', 'revision': 'fixture'})

class ConsoleConsumerTests(unittest.TestCase):
    """覆盖控制台面向消费者的授权、证据一致性及隐私约束。"""
    def test_static_diagnostics_never_echo_exception_text(self):
        """验证常见校验异常映射到固定诊断码，任意异常原文不会泄露。"""
        self.assertEqual(console.validation_error(ValueError('artifact content checksum mismatch or missing weights'), 'artifact')['code'], 'artifact_checksum_invalid')
        self.assertEqual(console.validation_error(ValueError('human semantic review required for dataset_hash=private'), 'dataset')['code'], 'dataset_semantic_unreviewed')
        self.assertEqual(console.validation_error(ValueError('human privacy confirmation required'), 'dataset')['code'], 'dataset_privacy_unreviewed')
        self.assertNotIn('password=secret', json.dumps(console.validation_error(RuntimeError('password=secret'), 'artifact')))

    def test_database_missing_columns_reason_survives(self):
        """验证缺列诊断保留、历史模型版本仍可见，但数据库未就绪时不可分类。"""
        with patch.object(console.repo, 'readiness', return_value={'ready': False, 'missing_tables': [], 'missing_columns': {'topic_classification_predictions': ['scores']}}), patch.object(console.repo, 'model_versions', return_value=['old']), patch.object(console, 'registered_models', return_value=[]), patch.object(console, 'jobs', return_value=[]):
            result = console.availability()
        self.assertEqual(result['checks'][1]['code'], 'schema_missing')
        self.assertEqual(result['model_versions'], ['old'])
        self.assertFalse(result['can_classify'])

    def test_current_filters_ignore_latest_stale_and_separate_human(self):
        """验证筛选使用当前输入的预测，区分最新过期预测及人工结果，并脱敏问题。"""
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from datetime import datetime
        from app.services.topic_classification.data import input_hash
        source = SimpleNamespace(id='source', original_question='姓名：张三，鞋坏了', created_at=datetime(2026, 1, 1),
                                 conversation_id='conversation', source_user_message_id='message', matched_review_id='review')
        common = {'source_id': source.id, 'scores': dict.fromkeys(LABEL_IDS, 0.1), 'model_version': 'v',
                  'taxonomy_version': TAXONOMY_VERSION, 'created_at': source.created_at, 'updated_at': source.created_at}
        stale = SimpleNamespace(**common, id='stale', input_hash='old', predicted_labels=['invoice'], status='predicted')
        current = SimpleNamespace(**common, id='current', input_hash=input_hash(source.original_question), predicted_labels=['quality'], status='predicted')
        human = SimpleNamespace(id='human', source_id=source.id, input_hash=input_hash(source.original_question),
                                labels=[], status='insufficient_context', reviewed_by_id='staff',
                                created_at=source.created_at, updated_at=source.created_at)
        def run(**filters):
            """按指定筛选条件读取固定来源、过期预测、当前预测及人工审核。

            参数：
                filters：透传给结果仓储的主题、当前预测及人工审核筛选条件。
            """
            session = MagicMock()
            session.__enter__.return_value = session
            session.scalars.side_effect = [MagicMock(all=lambda: [source]), MagicMock(all=lambda: [stale, current]),
                                          MagicMock(all=lambda: [human])]
            with patch.object(console.repo, 'get_session_factory', return_value=lambda: session):
                return console.repo.result_rows(model_version='v', **filters)
        result = run(topic='quality', current_prediction=True, has_human=True)
        self.assertEqual(result[0]['current_prediction']['id'], 'current')
        self.assertFalse(result[0]['latest_prediction']['current'])
        self.assertEqual(result[0]['human_current']['status'], 'insufficient_context')
        self.assertNotIn('张三', result[0]['question'])
        self.assertEqual(run(topic='invoice'), [])
        self.assertEqual(run(current_prediction=False), [])

    def test_accepted_model_version_gate_precedes_batch_reads(self):
        """验证接受时的模型版本不匹配会在读取任何来源批次前终止任务。"""
        with patch.object(batch, 'EncoderPredictor', return_value=FixturePredictor()), patch.object(batch.repo, 'list_source_batch') as read:
            with self.assertRaisesRegex(ValueError, 'artifact changed'):
                batch.run_batch(artifact_dir='fixture', expected_model_version='different')
        read.assert_not_called()

    def test_lock_released_without_unlink_and_duplicate_denied(self):
        """验证并发重复锁被拒绝，释放不删除锁文件且随后可以再次获取。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'task.lock'; first = MiningRuntimeControl(path); second = MiningRuntimeControl(path)
            first.acquire()
            try:
                with self.assertRaises(AlreadyRunningError): second.acquire()
            finally: console.release(first)
            self.assertTrue(path.exists())
            second.acquire(); console.release(second)
            self.assertTrue(path.exists())

    def test_partial_outcomes_preserved_before_predictor_failure(self):
        """验证后续来源读取失败会抛出异常，但此前持久化结果及游标已通过回调保留。"""
        from datetime import datetime
        rows = [{'source_id': 'one', 'raw_question': '商品坏了', 'input_hash': 'hash', 'created_at': datetime(2026, 1, 1)}]
        outcomes = []
        with patch.object(batch.repo, 'list_source_batch', side_effect=[rows, RuntimeError('fixture-private')]), patch.object(batch.repo, 'persist_prediction', return_value='persisted'):
            with self.assertRaises(RuntimeError):
                batch._run_with_predictor(FixturePredictor(), start_at=None, end_at=None, after=None, limit=2, batch_size=1, on_outcome=lambda row, cursor: outcomes.append((row, cursor)))
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(outcomes[0][0]['persistence_outcome'], 'persisted')
        self.assertEqual(outcomes[0][1]['source_id'], 'one')

    def test_report_recomputed_and_extras_not_exposed(self):
        """验证报告重算指标、隐藏额外私密配置，并拒绝指标篡改和隐私确认失效。"""
        dataset = fixture_dataset(); report = evaluate(FixturePredictor(), dataset['splits']['test'], split_hash=dataset['split_hashes']['test'])
        report.update(dataset_hash=dataset['dataset_hash'], split_hashes=dataset['split_hashes'], baseline_configuration={'base_url': 'secret-endpoint'})
        identifier = str(uuid4()); payload = {'id': identifier, 'created_at': '2026-10-08', 'dataset': dataset, 'report': report, 'predictions': report['predictions']}
        payload['evidence_hash'] = fingerprint({k: payload[k] for k in ('report', 'dataset', 'predictions')})
        with tempfile.TemporaryDirectory() as tmp, patch.object(console, 'config', return_value={'reports': Path(tmp)}):
            path = Path(tmp)/(identifier+'.json'); path.write_text(json.dumps(payload), encoding='utf-8')
            value = console.report_detail(identifier)
            self.assertNotIn('secret-endpoint', json.dumps(value))
            self.assertIn('证据不足', value['conclusions']['quality'])
            tampered = copy.deepcopy(payload); tampered['report']['metrics']['micro_f1'] = 0.99
            tampered['evidence_hash'] = fingerprint({k: tampered[k] for k in ('report', 'dataset', 'predictions')})
            path.write_text(json.dumps(tampered), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'evaluation_payload'): console.report_detail(identifier)
            tampered = copy.deepcopy(payload); tampered['dataset']['splits']['test'][0]['privacy_confirmed'] = False
            path.write_text(json.dumps(tampered), encoding='utf-8')
            with self.assertRaises(ValueError): console.report_detail(identifier)

    def test_registry_unknown_key_never_falls_back_and_paths_stay_private(self):
        """验证未知注册键不回退，缺失模型返回固定原因且不暴露私有路径或非法模式。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = root / 'registry.json'
            registry.write_text(json.dumps([{'model_key': 'broken', 'display_name': 'Unavailable',
                'artifact_dir': str(root / 'missing'), 'dataset': str(root / 'dataset.json'),
                'data_mode': 'synthetic_experiment'}]), encoding='utf-8')
            with patch.object(console, 'config', return_value={'registry': registry, 'runtime': root, 'device': 'cpu'}):
                entries = console.registered_models(console.config())
                with self.assertRaises(console.UnknownModel):
                    console.resolve_model(entries, 'unknown')
                value = console.candidate(entries[0])
                self.assertFalse(value['validated'])
                self.assertEqual(value['blocked_reason']['code'], 'artifact_missing')
                self.assertNotIn(str(root), json.dumps(value))
                registry.write_text(json.dumps([dict(json.loads(registry.read_text())[0], data_mode='automatic')]))
                with self.assertRaises(ValueError):
                    console.registered_models(console.config())

    def test_accepted_snapshot_blocks_artifact_and_dataset_changes(self):
        """验证接受的模型快照会发现数据集内容及模型权重在任务开始后的变更。"""
        from app.services.topic_classification.model import file_hash
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); artifact = root / 'model'; artifact.mkdir()
            metadata = artifact / 'metadata.json'; metadata.write_text('{}')
            weights = artifact / 'weights.bin'; weights.write_bytes(b'original')
            dataset = root / 'dataset.json'; dataset.write_text('{}')
            accepted = console.AcceptedModel('chosen', artifact, dataset, 'cpu', root, root,
                'synthetic_experiment', 'synthetic_model_prelabels', 'a' * 64,
                file_hash(metadata), file_hash(dataset), console.artifact_signature(artifact))
            accepted.check()
            dataset.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'dataset_changed'):
                accepted.check()
            dataset.write_text('{}')
            weights.write_bytes(b'different weights')
            with self.assertRaisesRegex(ValueError, 'artifact_changed'):
                accepted.check()

    def test_synthetic_report_rebuild_keeps_prelabels_and_rejects_source_forgery(self):
        """验证合成报告重建保留预标注来源，并拒绝缺失模型绑定、指标及来源伪造。"""
        from app.services.topic_classification.data import prepare_synthetic_dataset, SYNTHETIC_EXPERIMENT
        human = fixture_dataset()
        rows = [dict(row, source='synthetic', source_refs=[{'source': 'synthetic'}],
                     annotation_status='prelabel', human_reviewed=False, privacy_confirmed=False,
                     privacy_reviewer=None, annotator=None)
                for split in human['splits'].values() for row in split]
        dataset = prepare_synthetic_dataset(rows)
        metadata = {'taxonomy': load_taxonomy(), 'taxonomy_hash': fingerprint(load_taxonomy()),
                    'taxonomy_version': TAXONOMY_VERSION, 'label_ids': list(LABEL_IDS),
                    'input_version': INPUT_VERSION, 'trained': True,
                    'thresholds': dict.fromkeys(LABEL_IDS, .5), 'threshold_source': 'validation',
                    'dataset_hash': dataset['dataset_hash'], 'split_hashes': dataset['split_hashes'],
                    'data_mode': SYNTHETIC_EXPERIMENT, 'evaluation_source': 'synthetic_model_prelabels'}
        metadata['model_version'] = fingerprint(metadata)
        predictor = FixturePredictor(); predictor.metadata = metadata; predictor.model_version = metadata['model_version']
        report = evaluate(predictor, dataset['splits']['test'],
                          split_hash=dataset['split_hashes']['test'], data_mode=SYNTHETIC_EXPERIMENT)
        report.update(dataset_hash=dataset['dataset_hash'], split_hashes=dataset['split_hashes'],
                      model_metadata=metadata, artifact_identity='b' * 64, dataset_identity='c' * 64)
        identifier = str(uuid4())
        payload = {'report': report, 'dataset': dataset, 'predictions': report['predictions'], 'created_at': '2026-10-09'}
        payload['evidence_hash'] = fingerprint({k: payload[k] for k in ('report', 'dataset', 'predictions')})
        with tempfile.TemporaryDirectory() as tmp, patch.object(console, 'config', return_value={'reports': Path(tmp)}):
            path = Path(tmp) / (identifier + '.json'); path.write_text(json.dumps(payload), encoding='utf-8')
            first = console.report_detail(identifier)
            self.assertEqual(first, console.report_detail(identifier))
            self.assertEqual(first['report']['evaluation_source'], 'synthetic_model_prelabels')
            self.assertTrue(all('synthetic_prelabel_labels' in row and 'human_truth_labels' not in row
                                for row in first['report']['errors']))
            unbound = copy.deepcopy(payload); unbound['report'].pop('model_metadata')
            unbound['evidence_hash'] = fingerprint({k: unbound[k] for k in ('report', 'dataset', 'predictions')})
            path.write_text(json.dumps(unbound), encoding='utf-8')
            with patch.object(console, 'registered_models', return_value=[]):
                with self.assertRaisesRegex(ValueError, 'model binding unavailable'):
                    console.report_detail(identifier)
            payload['report']['metrics']['micro_f1'] = .99
            payload['evidence_hash'] = fingerprint({k: payload[k] for k in ('report', 'dataset', 'predictions')})
            path.write_text(json.dumps(payload), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'evaluation_payload'):
                console.report_detail(identifier)
            payload['report']['evaluation_source'] = 'human_confirmed'
            path.write_text(json.dumps(payload), encoding='utf-8')
            with self.assertRaises(ValueError):
                console.report_detail(identifier)

    def test_http_execution_only_accepts_registered_key_not_server_controls(self):
        """验证执行请求只接受已注册模型键，不接受服务端路径、设备、命令或模式控制。"""
        from app.api.routes.topics import BatchRequest, EvaluationRequest
        from pydantic import ValidationError
        for schema in (BatchRequest, EvaluationRequest):
            for extra in ({'artifact_dir': '/private'}, {'dataset': '/private'}, {'device': 'cuda'},
                          {'command': 'train'}, {'data_mode': 'synthetic_experiment'}):
                with self.assertRaises(ValidationError):
                    schema.model_validate({'model_key': 'chosen', **extra})
            with self.assertRaises(ValidationError):
                schema.model_validate({})

    def test_legacy_report_without_declared_source_stays_unknown(self):
        """验证未声明数据模式及评价来源的历史报告保持未知，不擅自标记人工真值。"""
        dataset = fixture_dataset()
        report = evaluate(FixturePredictor(), dataset['splits']['test'], split_hash=dataset['split_hashes']['test'])
        report.pop('data_mode'); report.pop('evaluation_source')
        report.update(dataset_hash=dataset['dataset_hash'], split_hashes=dataset['split_hashes'])
        identifier = str(uuid4())
        payload = {'report': report, 'dataset': dataset, 'predictions': report['predictions'], 'created_at': '2026-10-09'}
        payload['evidence_hash'] = fingerprint({k: payload[k] for k in ('report', 'dataset', 'predictions')})
        with tempfile.TemporaryDirectory() as tmp, patch.object(console, 'config', return_value={'reports': Path(tmp)}):
            (Path(tmp) / (identifier + '.json')).write_text(json.dumps(payload), encoding='utf-8')
            result = console.report_detail(identifier)
            self.assertIsNone(result['data_mode'])
            self.assertIsNone(result['evaluation_source'])
            self.assertIsNone(result['report']['data_mode'])
            self.assertIsNone(console.reports()[0]['evaluation_source'])

    def test_task_reader_keeps_snapshot_without_blocking_atomic_progress(self):
        """验证打开的读取句柄保留旧快照，同时允许任务进度原子替换为新内容。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = {'id': 'io-boundary', 'state': 'queued'}
            console.save_job(job, root)
            target = root / 'jobs' / 'io-boundary.json'
            with console._json_reader(target) as reader:
                console.save_job({**job, 'state': 'running'}, root)
                self.assertEqual(json.load(reader)['state'], 'queued')
                self.assertEqual(console.load(target)['state'], 'running')

    def test_dataset_validation_cache_rejects_in_place_privacy_or_mode_changes(self):
        """验证数据校验缓存按内容识别隐私确认变更，并拒绝未授权的模式切换。"""
        dataset = fixture_dataset()
        console.checked_dataset(dataset)
        same_content = copy.deepcopy(dataset)
        console.checked_dataset(same_content)
        same_content['splits']['test'][0]['privacy_confirmed'] = False
        with self.assertRaises(ValueError):
            console.checked_dataset(same_content)
        with self.assertRaisesRegex(ValueError, 'explicit matching authorization'):
            console.checked_dataset(dataset, data_mode='synthetic_experiment')
        console.checked_dataset(dataset)

if __name__ == '__main__': unittest.main()
