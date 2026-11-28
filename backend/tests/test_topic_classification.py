"""验证主题分类的脱敏、标签、数据切分与评估约束；受控原话不代表分类质量或真实训练验收。"""
import unittest
import json
import tempfile
from pathlib import Path
from app.services.topic_classification.taxonomy import LABEL_IDS, TAXONOMY_VERSION, validate_labels, load_taxonomy
from app.services.topic_classification.data import prepare_input, input_hash, INPUT_VERSION, fingerprint, require_data_mode, HUMAN_REVIEWED, SYNTHETIC_EXPERIMENT
from app.services.topic_classification.baselines import RulePredictor, LLMPredictor
from app.services.topic_classification.model import select_labels, EncoderPredictor, validate_metadata
from app.services.topic_classification.evaluation import metrics, evaluate, validate_frozen_evaluation


class TopicBehaviorTests(unittest.TestCase):
    """覆盖分类输入、模型元数据及冻结评估的拒绝条件。"""
    def test_other_exclusive_with_concrete_topic(self):
        """验证兜底标签 other 不能与具体主题同时作为有效标注。"""
        with self.assertRaises(ValueError): validate_labels(['other','quality'])
    def test_raw_question_privacy_preserves_requests(self):
        """验证输入脱敏保留业务诉求，且输入摘要随脱敏结果而非隐私字段变化。"""
        text = prepare_input('姓名：张三，账号：abc123，请改地址，鞋坏了要退款')
        self.assertNotIn('张三',text); self.assertNotIn('abc123',text)
        self.assertIn('改地址',text); self.assertIn('坏了要退款',text)
        self.assertEqual(input_hash(text),input_hash('姓名：张三，账号：abc123，请改地址，鞋坏了要退款'))
        self.assertNotEqual(input_hash('我要退款'),input_hash('我要开发票'))
    def test_no_inferred_return(self):
        """验证规则模型不把质量问题推断为退货，并对无信息输入保留不确定状态。"""
        rows = RulePredictor().predict_batch(['鞋坏了','买大了想换小一号','嗯？'])
        self.assertEqual(rows[0]['predicted_labels'],['quality'])
        self.assertEqual(rows[1]['predicted_labels'],['returns_exchange','size'])
        self.assertEqual(rows[2]['status'],'uncertain'); self.assertEqual(rows[2]['predicted_labels'],[])
    def test_other_conflict_uncertain(self):
        """验证兜底主题与具体主题同时超过阈值时返回不确定结果。"""
        scores = dict.fromkeys(LABEL_IDS,0.0); scores.update(other=.9,quality=.9)
        self.assertEqual(select_labels(scores,dict.fromkeys(LABEL_IDS,.5)),([], 'uncertain'))
    def test_unavailable_and_paid_hard_fail(self):
        """验证模型文件缺失及未授权的付费基线调用直接抛出异常。"""
        with self.assertRaises(FileNotFoundError): EncoderPredictor('.tmp/nonexistent-topic-artifact')
        with self.assertRaises(ValueError): LLMPredictor(model='x',base_url='x',api_key='x')
    def test_zero_support_unevaluable(self):
        """验证无真实样本支持的类别不产生可评估的 F1 分数。"""
        report = metrics([['quality']],[['quality']])
        self.assertIsNone(report['per_class']['invoice']['f1'])
        self.assertEqual(report['supported_class_count'],1)
    def test_artifact_label_order_and_threshold_hard_fail(self):
        """验证加载模型时拒绝标签顺序错误和非有限阈值，不继续加载权重。"""
        metadata = {'taxonomy':load_taxonomy(),'taxonomy_hash':fingerprint(load_taxonomy()),'taxonomy_version':TAXONOMY_VERSION,'label_ids':list(LABEL_IDS),'input_version':INPUT_VERSION,'trained':True,'thresholds':dict.fromkeys(LABEL_IDS,.5)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'metadata.json'
            metadata['label_ids'] = list(reversed(LABEL_IDS))
            path.write_text(json.dumps(metadata),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'order'): EncoderPredictor(tmp)
            metadata['label_ids'] = list(LABEL_IDS)
            metadata['thresholds']['quality'] = float('nan')
            path.write_text(json.dumps(metadata),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'threshold'): EncoderPredictor(tmp)
    def test_exact_dedup_group_and_manifest_tampering(self):
        """验证精确去重、人工语义审核、训练增强来源及切分血缘的完整性。"""
        from app.services.topic_classification.data import prepare_dataset, validate_dataset, attach_augmentations
        texts = ['鞋坏了','鞋坏了','想开电子发票','请问还剩几双库存','我忘记登录密码了']
        tags = ['quality','quality','invoice','stock','account']
        rows = [{'id':str(i),'original_question':text,'source_refs':[{'conversation_id':str(i)}],'privacy_confirmed':True,'privacy_reviewer':'fixture','taxonomy_version':TAXONOMY_VERSION,'input_version':INPUT_VERSION,'labels':[tags[i]],'classification_status':'predicted','annotation_status':'human_confirmed','annotation_revision':'fixture-v1','annotator':'fixture','annotation_method':'fixture','annotation_audit':[],'data_version':'fixture-only'} for i,text in enumerate(texts)]
        with self.assertRaisesRegex(ValueError,'semantic review') as error:
            prepare_dataset(rows,semantic_review={})
        digest = str(error.exception).split('dataset_hash=')[1]
        dataset = prepare_dataset(rows,semantic_review={'dataset_hash':digest,'confirmed':True,'reviewer':'fixture-only','revision':'fixture'})
        validate_dataset(dataset)
        self.assertEqual(dataset['dedup'],{'source_samples':5,'unique_inputs':4})
        parent = dataset['splits']['train'][0]
        heldout = dataset['splits']['test'][0]
        augmented = {'id':'augmentation','original_question':'商品已经损坏了','labels':parent['labels'],'augmentation_parent':heldout['id'],'parent_input_hash':heldout['input_hash'],'parent_split_hash':dataset['split_hashes']['train'],'privacy_confirmed':True,'human_confirmed':True,'reviewer':'fixture'}
        with self.assertRaisesRegex(ValueError,'train parent'): attach_augmentations(dataset,[augmented])
        augmented.update(augmentation_parent=parent['id'],parent_input_hash=parent['input_hash'],original_question=heldout['original_question'])
        with self.assertRaisesRegex(ValueError,'held-out'): attach_augmentations(dataset,[augmented])
        sample = dataset['splits']['test'][0]
        sample['group_id'] = 'tampered'
        dataset['split_hashes']['test'] = fingerprint(dataset['splits']['test'])
        with self.assertRaisesRegex(ValueError,'lineage'): validate_dataset(dataset)
    def test_encoder_rejects_reseeded_heldout(self):
        """验证即使原问题摘要一致，重新随机切分的留出集也不能用于冻结评估。"""
        from app.services.topic_classification.evaluation import validate_frozen_evaluation
        metadata = {'dataset_hash':'same-original-questions','split_hashes':{'train':'train-seed42','validation':'val-seed42','test':'test-seed42'}}
        dataset = {'dataset_hash':'same-original-questions','split_hashes':dict(metadata['split_hashes'])}
        validate_frozen_evaluation(metadata,dataset)
        # 原问题仍相同，但重切分可把训练样本放进test，必须拒绝评价。
        dataset['split_hashes'].update(train='train-seed43',test='test-seed43')
        with self.assertRaisesRegex(ValueError,'original frozen'): validate_frozen_evaluation(metadata,dataset)
    def test_mode_source_gate_preserves_only_legacy_human_defaults(self):
        """验证仅兼容历史人工来源默认值，合成实验必须显式授权且来源匹配。"""
        require_data_mode({})
        require_data_mode({'data_mode': HUMAN_REVIEWED, 'evaluation_source': 'human_confirmed'})
        with self.assertRaisesRegex(ValueError, 'human-reviewed evaluation source'):
            require_data_mode({'evaluation_source': 'synthetic_model_prelabels'})
        synthetic = {'data_mode': SYNTHETIC_EXPERIMENT, 'evaluation_source': 'synthetic_model_prelabels'}
        with self.assertRaisesRegex(ValueError, 'explicit matching authorization'):
            require_data_mode(synthetic)
        require_data_mode(synthetic, SYNTHETIC_EXPERIMENT)
        with self.assertRaisesRegex(ValueError, 'synthetic experiment evaluation source'):
            require_data_mode({'data_mode': SYNTHETIC_EXPERIMENT}, SYNTHETIC_EXPERIMENT)

    def test_static_metadata_validates_version_without_loading_weights(self):
        """验证静态元数据无需加载权重即可检查授权及模型版本与内容的一致性。"""
        metadata = {
            'taxonomy': load_taxonomy(), 'taxonomy_hash': fingerprint(load_taxonomy()),
            'taxonomy_version': TAXONOMY_VERSION, 'label_ids': list(LABEL_IDS),
            'input_version': INPUT_VERSION, 'trained': True,
            'thresholds': dict.fromkeys(LABEL_IDS, .5), 'threshold_source': 'validation',
            'split_hashes': {'train': 'train', 'validation': 'validation', 'test': 'test'},
            'data_mode': SYNTHETIC_EXPERIMENT, 'evaluation_source': 'synthetic_model_prelabels',
        }
        metadata['model_version'] = fingerprint(metadata)
        validate_metadata(metadata, data_mode=SYNTHETIC_EXPERIMENT)
        with self.assertRaisesRegex(ValueError, 'explicit matching authorization'):
            validate_metadata(metadata)
        metadata['thresholds']['quality'] = .6
        with self.assertRaisesRegex(ValueError, 'model version content mismatch'):
            validate_metadata(metadata, data_mode=SYNTHETIC_EXPERIMENT)

    def test_frozen_evaluation_requires_all_splits_and_separate_sources(self):
        """验证冻结评估要求三个完整切分，且不能混用合成预标注与人工真值。"""
        metadata = {'dataset_hash': 'dataset', 'split_hashes': {'test': 'test'}}
        with self.assertRaisesRegex(ValueError, 'original frozen'):
            validate_frozen_evaluation(metadata, dict(metadata))
        metadata['split_hashes'].update(train='train', validation='validation')
        metadata.update(data_mode=SYNTHETIC_EXPERIMENT, evaluation_source='synthetic_model_prelabels')
        dataset = dict(metadata)
        validate_frozen_evaluation(metadata, dataset)
        dataset = {**dataset, 'data_mode': HUMAN_REVIEWED, 'evaluation_source': 'human_confirmed'}
        with self.assertRaisesRegex(ValueError, 'explicit matching authorization'):
            validate_frozen_evaluation(metadata, dataset)

    def test_evaluation_checks_snapshot_before_each_inference(self):
        """验证每批推理前都检查冻结快照，第二批失效后不再调用预测器。"""
        from unittest.mock import Mock
        predictor = RulePredictor()
        predictor.predict_batch = Mock(wraps=predictor.predict_batch)
        rows = [
            {'id': str(i), 'original_question': text, 'input_hash': input_hash(text),
             'group_id': str(i), 'labels': ['quality'], 'classification_status': 'predicted',
             'annotation_status': 'human_confirmed', 'privacy_confirmed': True,
             'privacy_reviewer': 'fixture'}
            for i, text in enumerate(['鞋坏了', '商品损坏了'])
        ]
        guard = Mock(side_effect=[None, ValueError('frozen input changed')])
        with self.assertRaisesRegex(ValueError, 'frozen input changed'):
            evaluate(predictor, rows, split_hash='fixture', batch_size=1, before_inference=guard)
        self.assertEqual(guard.call_count, 2)
        predictor.predict_batch.assert_called_once_with(['鞋坏了'])


if __name__ == '__main__': unittest.main()
