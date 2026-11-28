"""验证观测控制台的用量、费用、分页、隐私投影与追踪统计边界；不连接模型、业务数据库或 Langfuse。"""
from unittest.mock import patch

import httpx

from app.services.observability import console as c


def generation(oid, bucket='cost_intent_order', **fields):
    """构造生成观测记录，显式用量默认附带供应商来源标记。

    参数：
        oid：观测记录标识，用于去重和追踪明细断言。
        bucket：观测名称，默认归属于订单意图费用桶。
        fields：覆盖默认记录的字段，可注入用量、费用、时间或元数据边界。
    """
    if 'usageDetails' in fields:
        fields.setdefault('metadata', {'aiden_usage_source': 'provider',
                                       'aiden_provider_usage': fields['usageDetails']})
    return {'id': oid, 'traceId': 'trace', 'type': 'GENERATION', 'name': bucket,
            'usageDetails': {}, 'costDetails': {}, **fields}


def test_missing_usage_zero_and_per_field_coverage():
    """验证缺失用量不当作零，逐字段覆盖率独立计算，未验证历史用量不计入。"""
    rows = [generation('missing'), generation('zero', usageDetails={'input': 0, 'output': 0, 'total': 0}),
            generation('partial', usageDetails={'input': 4})]
    value = c.tokens(rows)
    assert value['input'] == 4 and value['output'] == 0
    assert value['field_coverage']['input'] == {'known': 2, 'missing': 1}
    assert value['field_coverage']['total'] == {'known': 1, 'missing': 2}
    assert c.tokens([rows[0]])['total'] is None
    assert c.tokens([generation('historical', usageDetails={'total': 999}, metadata={})])['total'] is None


def test_cost_only_resolved_details_currency_and_zero():
    """验证费用只取已解析字段，明确零值保留，并按币种分别判断完整程度。"""
    rows = [generation('missing', calculatedTotalCost=999), generation('zero', costDetails={'total': 0}),
            generation('eur', costDetails={'total': 2}, currency='EUR')]
    by_currency = {v['currency']: v for v in c.costs(rows)}
    assert by_currency['USD']['known_cost'] == 0
    assert by_currency['USD']['known_generations'] == 1
    assert by_currency['USD']['total_generations'] == 2
    assert by_currency['USD']['completeness'] == 'partial'
    assert by_currency['EUR']['known_cost'] == 2
    assert by_currency['EUR']['known_generations'] == by_currency['EUR']['total_generations'] == 1
    assert by_currency['EUR']['completeness'] == 'complete'
    eur_unknown = c.costs([generation('eur-missing', currency='EUR')])[0]
    assert eur_unknown['currency'] == 'EUR' and eur_unknown['known_cost'] is None
    assert eur_unknown['known_generations'] == 0 and eur_unknown['total_generations'] == 1
    assert eur_unknown['completeness'] == 'unknown'
    multiple_known = {row['currency']: row for row in c.costs([
        generation('usd-known', costDetails={'total': 1}),
        generation('eur-known', costDetails={'total': 2}, currency='EUR'),
    ])}
    assert multiple_known['USD']['completeness'] == 'complete'
    assert multiple_known['EUR']['completeness'] == 'complete'


def test_root_status_missing_and_child_failure():
    """验证根完成状态未知时不推断成功，子节点失败不覆盖显式根状态及在线来源。"""
    root = {'id': 'root', 'type': 'CHAIN', 'name': 'aiden_support', 'isRootObservation': True,
            'endTime': '2026-10-01T00:01:00Z', 'level': 'DEFAULT'}
    child = generation('child', parentObservationId='root', level='ERROR')
    assert c.status(root) == 'unknown'
    root['metadata'] = {'aiden_completion': 'success', 'aiden_source': 'online'}
    assert c.trace_summary('trace', [root, child])['status'] == 'success'
    assert c.is_online([root, child])
    root['metadata']['aiden_source'] = 'evaluation'
    assert not c.is_online([root, child])


def test_cursor_deduplication_and_explicit_truncation():
    """验证游标分页按观测标识去重，达到读取上限时明确返回截断状态。"""
    responses = [httpx.Response(200, json={'data': [generation('a')], 'meta': {'cursor': 'next'}}),
                 httpx.Response(200, json={'data': [generation('a'), generation('b')], 'meta': {}})]
    class Client:
        """依次返回两页重叠观测的 HTTP 客户端替身。"""
        def __init__(self, **kwargs):
            """初始化分页调用计数。

            参数：
                kwargs：真实客户端构造选项，本替身不使用。
            """
            self.calls = 0
        def __enter__(self):
            """返回客户端自身供上下文请求使用。"""
            return self
        def __exit__(self, *args):
            """结束客户端上下文，不处理异常。

            参数：
                args：上下文退出时提供的异常类型、异常对象及回溯。
            """
            pass
        def get(self, url, params):
            """返回下一页预设响应并递增请求计数。

            参数：
                url：读取器请求的观测接口地址，本替身不发起网络请求。
                params：请求携带的分页及筛选参数，本替身按调用顺序响应。
            """
            response = responses[self.calls]
            response.request = httpx.Request('GET', 'https://example.invalid')
            self.calls += 1
            return response
    with patch.object(c.settings, 'langfuse_enabled', True), patch.object(c.httpx, 'Client', Client):
        rows, truncated, error = c.read_rows(limit=2)
        assert {r['id'] for r in rows} == {'a', 'b'} and not truncated and error is None
        rows, truncated, error = c.read_rows(limit=1)
        assert len(rows) == 1 and truncated and error is None


def test_multi_intent_request_keeps_shared_generation_once():
    """验证按意图选择请求后仍完整统计整条追踪，共享分类调用只归属一次。"""
    root = {'id': 'root', 'traceId': 'trace', 'type': 'CHAIN', 'name': 'aiden_support',
            'isRootObservation': True, 'metadata': {'aiden_source': 'online'}}
    rows = [root, generation('shared', 'cost_bucket_intent_classification', costDetails={'total': 1}),
            generation('order', costDetails={'total': 2}),
            generation('logistics', 'cost_intent_logistics', costDetails={'total': 3})]
    with patch.object(c, 'read_rows', return_value=(rows, False, None)):
        result = c.query(kind='overview', limit=20, intent='order')['data']
    assert result['counts']['generations'] == 3
    assert result['costs'][0]['known_cost'] == 6
    attribution = {r['bucket']: r for r in result['attribution']}
    assert attribution['intent_classification']['generations'] == 1
    assert sum(r['costs'][0]['known_cost'] for r in attribution.values()) == 6
    assert c.trace_summary('trace', rows)['intents'] == []


def test_availability_without_fake_fallback():
    """验证未配置、鉴权、接口不支持和连接失败均有明确状态，不伪造回退数据或泄密。"""
    class Client:
        """模拟鉴权、接口及连接错误的客户端。"""
        code = 401
        def __init__(self, **kwargs):
            """接受真实客户端构造参数，不建立网络连接。

            参数：
                kwargs：客户端连接及认证配置，本替身不使用。
            """
            pass
        def __enter__(self):
            """返回当前客户端替身。"""
            return self
        def __exit__(self, *args):
            """退出客户端上下文，不吞掉异常。

            参数：
                args：退出时的异常类型、异常对象及回溯。
            """
            pass
        def get(self, url, params):
            """按类属性返回 HTTP 错误，或抛出含私密文本的连接错误。

            参数：
                url：读取器请求的地址，本替身不访问。
                params：请求查询参数，本替身不解析。
            """
            if self.code == 0:
                raise httpx.ConnectError('private upstream secret')
            return httpx.Response(self.code, json={}, request=httpx.Request('GET', 'https://example.invalid'))
    with patch.object(c.settings, 'langfuse_enabled', False):
        assert c.read_rows(limit=10) == ([], False, 'unconfigured')
    with patch.object(c.settings, 'langfuse_enabled', True), patch.object(c.httpx, 'Client', Client):
        for code, state in [(401, 'auth_failed'), (403, 'auth_failed'), (410, 'unsupported'), (404, 'unsupported'), (0, 'connection_failed')]:
            Client.code = code
            response = c.query(kind='overview', limit=10)
            assert response['state'] == state and response['data'] is None
            assert 'private' not in str(response)
    with patch.object(c, 'read_rows', return_value=([], False, None)):
        assert c.query(kind='overview', limit=10)['state'] == 'empty'


def test_real_graph_root_not_trace_wrapper_and_missing_parent():
    """验证选择真实图根而非追踪包装，并在截断明细中报告缺失父节点。"""
    wrapper = {'id': 'wrapper', 'traceId': 'trace', 'name': 'aiden_support', 'isRootObservation': True}
    root = {'id': 'graph', 'traceId': 'trace', 'name': 'aiden_support', 'parentObservationId': 'wrapper',
            'metadata': {'is_langchain_root': True}, 'startTime': '2026-10-01T00:00:00Z',
            'endTime': '2026-10-01T00:00:02Z'}
    assert c.root_rows([wrapper, root]) == [root]
    assert c.durations([root]) == {'samples': 1, 'mean_ms': 2000, 'p50_ms': 2000, 'p95_ms': 2000}
    with patch.object(c, 'read_rows', return_value=([root], True, None)):
        detail = c.query(kind='detail', source='all', limit=10)['data']
    assert detail['structure']['missing_parents'] == 1 and detail['structure']['truncated']


def test_provider_response_metadata_preserves_missing_and_confirmed_zero():
    """验证供应商回调保留明确的零值和部分字段，不补造缺失的总用量。"""
    from types import SimpleNamespace
    from app.services.observability.callback import SupportCallbackHandler
    from langfuse.langchain import CallbackHandler
    captured = []
    observation = SimpleNamespace(update=lambda **kwargs: captured.append(kwargs))
    handler = object.__new__(SupportCallbackHandler)
    handler.runs = {'generation': observation}
    response = SimpleNamespace(generations=[[SimpleNamespace(message=SimpleNamespace(
        usage_metadata={'input_tokens': 0, 'output_tokens': 4}))]], llm_output=None)
    with patch.object(CallbackHandler, 'on_llm_end'):
        handler.on_llm_end(response, run_id='generation')
    marker = captured[0]['metadata']
    row = generation('generation', metadata=marker)
    assert c.tokens([row])['input'] == 0
    assert c.tokens([row])['output'] == 4
    assert c.tokens([row])['total'] is None


def test_detail_projection_never_exposes_payload_or_arbitrary_metadata():
    """验证明细投影隐藏正文、任意元数据及上游错误原文，仅暴露白名单统计字段。"""
    row = generation('safe-id', name='sensitive unknown name', input='sensitive input',
                     output='sensitive output', prompt='sensitive prompt',
                     statusMessage='sensitive upstream error', level='ERROR',
                     metadata={'phone': 'sensitive phone', 'arbitrary': 'sensitive metadata'},
                     usageDetails={'total': 0, 'private_field': 999},
                     costDetails={'total': 0, 'private_field': 999})
    projected = c.observation_summary(row)
    assert 'sensitive' not in str(projected)
    assert projected['error_summary'] == 'upstream_observation_error'
    assert projected['usage_details'] == {'total': 0}
    assert projected['costs'][0]['known_cost'] == 0
    assert projected['tokens']['total'] is None


def test_latest_record_follows_matched_scope_not_read_batch():
    """验证最新记录时间依据匹配范围计算，无匹配筛选返回空结果及空时间。"""
    root = {'id': 'root', 'traceId': 'trace', 'type': 'CHAIN', 'name': 'aiden_support',
            'isRootObservation': True, 'startTime': '2026-10-01T00:00:00Z',
            'metadata': {'aiden_source': 'online'}}
    other = generation('other')
    other['traceId'] = 'other'
    other['startTime'] = '2026-10-02T00:00:00Z'
    with patch.object(c, 'read_rows', return_value=([root, other], False, None)):
        online = c.query(kind='overview', limit=20)
        unmatched = c.query(kind='overview', limit=20, model='missing')
    assert online['latest_record_at'] == '2026-10-01T00:00:00+00:00'
    assert online['coverage']['generations_read'] == 1
    assert online['coverage']['matched_generations'] == 0
    assert unmatched['state'] == 'empty' and unmatched['latest_record_at'] is None


def test_generation_token_trend_preserves_verified_usage_and_shared_bucket():
    """验证用量趋势按日期、模型和费用桶汇总，保留共享桶及未知字段并与总计一致。"""
    root = {'id': 'root', 'traceId': 'trace', 'type': 'CHAIN', 'name': 'aiden_support',
            'isRootObservation': True, 'startTime': '2026-10-01T23:59:00Z',
            'metadata': {'aiden_source': 'online'}}
    rows = [
        root,
        generation('shared', 'cost_bucket_intent_classification', model='model-a',
                   startTime='2026-10-01T23:59:30Z', costDetails={'total': 1},
                   usageDetails={'input': 5, 'output': 1, 'total': 6}),
        generation('order', model='model-a', startTime='2026-10-02T00:00:00Z',
                   costDetails={'total': 2}, usageDetails={'input': 0, 'output': 2, 'total': 2}),
        generation('logistics', 'cost_intent_logistics', model='model-b',
                   startTime='2026-10-02T08:00:00+08:00', costDetails={'total': 3}, currency='EUR',
                   usageDetails={'input': 3}),
        generation('unattributed', 'unknown-name', model='model-b',
                   startTime='2026-10-03T00:00:00Z', costDetails={'total': 0}, currency='EUR',
                   usageDetails={'total': 999}, metadata={}),
    ]
    with patch.object(c, 'read_rows', return_value=(rows, False, None)):
        result = c.query(kind='overview', limit=20, intent='order')['data']
    trend = result['token_trend']
    assert sum(row['generations'] for row in trend) == result['counts']['generations'] == 4
    shared = [row for row in trend if row['bucket'] == 'intent_classification']
    assert len(shared) == 1 and shared[0]['generations'] == 1
    assert {row['date'] for row in trend if row['bucket'] == 'logistics'} == {'2026-10-02'}
    assert any(row['bucket'] == 'unattributed' for row in trend)
    assert 'cost_trend' not in result
    assert all(set(row) == {'date', 'model', 'bucket', 'generations', 'tokens'} for row in trend)
    for field, expected in [('input', 8), ('output', 3), ('total', 8)]:
        assert sum(row['tokens'][field] or 0 for row in trend) == result['tokens'][field] == expected
    assert next(row for row in trend if row['bucket'] == 'unattributed')['tokens']['total'] is None
    assert next(row for row in trend if row['bucket'] == 'logistics')['tokens']['total'] is None
    for dimension in ('models', 'attribution'):
        for total in result['costs']:
            subtotal = sum(cost['known_cost'] for row in result[dimension] for cost in row['costs']
                           if cost['currency'] == total['currency'] and cost['known_cost'] is not None)
            assert subtotal == total['known_cost']


def test_employee_insights_cover_whole_selection_and_traceable_slow_items():
    """验证员工概览覆盖全部选择范围而非分页，慢请求及慢步骤可追溯且最多各五项。"""
    rows = []
    for index in range(7):
        tid = f'trace-{index}'
        root = {'id': f'root-{index}', 'traceId': tid, 'name': 'aiden_support',
                'startTime': '2026-10-01T00:00:00Z',
                'endTime': f'2026-10-01T00:00:0{index + 1}Z',
                'metadata': {'aiden_source': 'online'}}
        call = generation(f'call-{index}', traceId=tid, parentObservationId=root['id'],
                          model='model-a', startTime=root['startTime'], endTime=root['endTime'],
                          usageDetails={'input': 0, 'output': 0, 'total': 0},
                          costDetails={'total': index})
        rows.extend([root, call])
    with patch.object(c, 'read_rows', return_value=(rows, False, None)):
        overview = c.query(kind='overview', limit=100, page_size=1)['data']
        listing = c.query(kind='traces', limit=100, page_size=1)['data']
    assert len(listing['items']) == 1 and listing['total'] == 7
    assert overview['data_quality']['provider_verified'] == 7
    assert overview['data_quality']['cost_recorded'] == 7
    assert overview['tokens']['known_generations'] == 7
    assert overview['tokens']['total'] == 0
    assert set(overview['insights']) == {'facts', 'limitations'}
    assert overview['slow_items']['requests'][0]['trace_id'] == 'trace-6'
    assert overview['slow_items']['steps'][0]['observation_id'] == 'call-6'
    assert overview['slow_items']['steps'][0]['trace_id'] == 'trace-6'
    assert len(overview['slow_items']['requests']) == len(overview['slow_items']['steps']) == 5
    assert not any('trace-' in fact or 'call-' in fact for fact in overview['insights']['facts'])


def test_data_quality_missing_historical_partial_and_malformed_values():
    """验证数据质量区分缺失、未验证历史、部分供应商字段和畸形数据，保留有效零值。"""
    rows = [generation('missing', usageDetails=None, costDetails='invalid', metadata={}),
            generation('history', usageDetails={'total': 4}, metadata={}, costDetails={'total': 0}),
            generation('verified', usageDetails={'input': 0, 'output': 0, 'total': 0}),
            generation('partial', usageDetails={'input': 2}),
            generation('malformed', usageDetails=['invalid'], metadata={'aiden_usage_source': 'provider',
                                                                      'aiden_provider_usage': 'invalid'})]
    quality = c.data_quality(rows)
    assert quality == {'generations': 5, 'provider_verified': 1, 'usage_unrecorded': 2,
                       'usage_unverified': 1, 'cost_recorded': 1, 'cost_missing': 4}
    assert c.tokens(rows)['total'] == 0
    assert c.costs(rows)[0]['known_cost'] == 0
    assert c.costs(rows)[0]['completeness'] == 'partial'
    assert c.observation_summary(rows[0])['cost_details'] is None


def test_empty_reason_distinguishes_range_source_and_filters():
    """验证空结果原因分别识别无观测、来源排除和筛选排除，并报告对应覆盖数量。"""
    root = {'id': 'root', 'traceId': 'trace', 'name': 'aiden_support',
            'metadata': {'aiden_source': 'online'}}
    other = {'id': 'other', 'traceId': 'other', 'name': 'aiden_support',
             'metadata': {'aiden_source': 'evaluation'}}
    for rows, kwargs, reason, source_count, source_excluded, filter_excluded in [
        ([], {}, 'no_observations', 0, 0, 0),
        ([other], {}, 'source_excluded', 0, 1, 0),
        ([root, other], {'model': 'missing'}, 'filters_excluded', 1, 1, 1),
    ]:
        with patch.object(c, 'read_rows', return_value=(rows, False, None)):
            result = c.query(kind='overview', limit=20, **kwargs)
        assert result['state'] == 'empty' and result['availability']['query_verified']
        coverage = result['coverage']
        assert coverage['empty_reason'] == reason
        assert coverage['source_matched_traces'] == source_count
        assert coverage['excluded_by_source'] == source_excluded
        assert coverage['excluded_by_filters'] == filter_excluded
        assert coverage['matched_observations'] == 0


def test_invalid_cursor_contract_rejects_partial_batch():
    """验证分页元数据或游标类型非法时拒绝整批数据，不返回貌似完整的部分结果。"""
    class Client:
        """返回可变非法分页元数据的客户端替身。"""
        meta = None
        def __init__(self, **kwargs):
            """接收客户端构造选项，不访问真实服务。

            参数：
                kwargs：读取器传入的 HTTP 客户端选项，本替身忽略。
            """
            pass
        def __enter__(self):
            """返回客户端自身。"""
            return self
        def __exit__(self, *args):
            """退出请求上下文，不额外处理异常。

            参数：
                args：上下文退出提供的异常类型、异常对象及回溯。
            """
            pass
        def get(self, url, params):
            """返回带当前非法分页元数据和固定观测的成功响应。

            参数：
                url：被请求的观测地址，本替身不访问。
                params：分页请求参数，本替身不解析。
            """
            return httpx.Response(200, json={'data': [generation('a')], 'meta': self.meta},
                                  request=httpx.Request('GET', 'https://example.invalid'))
    with patch.object(c.settings, 'langfuse_enabled', True), patch.object(c.httpx, 'Client', Client):
        for invalid in [['not-a-mapping'], {'cursor': ['not-a-string']}]:
            Client.meta = invalid
            assert c.read_rows(limit=10) == ([], False, 'unsupported')


def test_v2_documented_total_cost_fallback_without_double_counting():
    """验证 v2 总费用仅在明确总额缺失时补用，不累加分项或覆盖明确零值。"""
    rows = [generation('fallback', costDetails={'input': 1, 'output': 2}, totalCost=3),
            generation('priority', costDetails={'total': 0}, totalCost=999),
            generation('missing', costDetails={'input': 1, 'output': 2})]
    assert c.resolved_cost(rows[0]) == 3
    assert c.resolved_cost(rows[1]) == 0
    assert c.resolved_cost(rows[2]) is None
    assert c.costs(rows)[0]['known_cost'] == 3
    assert c.costs(rows)[0]['known_generations'] == 2
    assert c.data_quality(rows)['cost_missing'] == 1
    root = {'id': 'root', 'traceId': 'trace', 'name': 'aiden_support',
            'metadata': {'aiden_source': 'online'}}
    with patch.object(c, 'read_rows', return_value=([root, *rows], False, None)):
        data = c.query(kind='overview', limit=20)['data']
    assert data['costs'][0]['known_cost'] == 3
    assert sum(item['costs'][0]['known_cost'] for item in data['models']) == 3
    assert sum(item['costs'][0]['known_cost'] for item in data['attribution']) == 3


def test_documented_v2_total_is_usd_not_relabelled_by_currency_field():
    """验证 v2 总额固定按美元计费，不被任意币种字段重标，分维度汇总保持一致。"""
    rows = [generation('v2-usd', totalCost=2, currency='EUR'),
            generation('explicit-eur', costDetails={'total': 3}, currency='EUR'),
            generation('zero-usd', totalCost=0, costCurrency='EUR')]
    values = {item['currency']: item for item in c.costs(rows)}
    assert values['USD']['known_cost'] == 2
    assert values['USD']['known_generations'] == 2
    assert values['EUR']['known_cost'] == 3
    root = {'id': 'root', 'traceId': 'trace', 'name': 'aiden_support',
            'totalCost': 999, 'metadata': {'aiden_source': 'online'}}
    with patch.object(c, 'read_rows', return_value=([root, *rows], False, None)):
        data = c.query(kind='overview', limit=20)['data']
    for dimension in ('models', 'attribution'):
        for total in data['costs']:
            assert sum(cost['known_cost'] for item in data[dimension] for cost in item['costs']
                       if cost['currency'] == total['currency']) == total['known_cost']
    assert data['data_quality']['cost_recorded'] == 3


def test_partial_provider_fields_never_claim_complete_usage_and_truncated_empty_is_unknown():
    """验证部分供应商字段不声称总用量完整，截断后筛选为空也不武断给出空原因。"""
    row = generation('partial', usageDetails={'input': 0, 'output': 2})
    quality = c.data_quality([row])
    usage = c.tokens([row])
    assert quality['provider_verified'] == usage['known_generations'] == 0
    assert usage['input'] == 0 and usage['output'] == 2 and usage['total'] is None
    assert usage['field_coverage']['total'] == {'known': 0, 'missing': 1}
    assert quality['usage_unrecorded'] == quality['usage_unverified'] == 0
    other = {'id': 'other', 'traceId': 'other', 'name': 'aiden_support',
             'metadata': {'aiden_source': 'evaluation'}}
    with patch.object(c, 'read_rows', return_value=([other], True, None)):
        result = c.query(kind='overview', limit=1)
    assert result['coverage']['empty_reason'] is None
    assert result['coverage']['excluded_by_source'] == 1
    assert result['coverage']['truncated']


def test_slow_steps_exclude_real_graph_and_wrapper_containers_not_nested_steps():
    """验证慢步骤排除图根及包装容器，但保留嵌套链节点和模型生成节点。"""
    timing = {'traceId': 'trace', 'startTime': '2026-10-01T00:00:00Z',
              'endTime': '2026-10-01T00:00:10Z'}
    wrapper = {'id': 'wrapper', 'name': 'aiden_support', 'isRootObservation': True, **timing}
    root = {'id': 'graph', 'name': 'aiden_support', 'parentObservationId': 'wrapper',
            'metadata': {'is_langchain_root': True, 'aiden_source': 'online'}, **timing}
    node = {'id': 'node', 'name': 'generate', 'type': 'CHAIN', 'parentObservationId': 'graph', **timing}
    call = generation('call', model='model-a', parentObservationId='node', **timing)
    rows = [wrapper, root, node, call]
    with patch.object(c, 'read_rows', return_value=(rows, False, None)):
        data = c.query(kind='overview', limit=20)['data']
    assert {step['observation_id'] for step in data['slow_items']['steps']} == {'node', 'call'}
    assert {step['type'] for step in data['slow_items']['steps']} == {'CHAIN', 'GENERATION'}
    assert all(step['duration_ms'] == 10000 for step in data['slow_items']['steps'])
    assert data['duration']['mean_ms'] == 10000
    assert len(data['slow_items']['requests']) == 1


def test_rootless_record_group_is_not_confirmed_processing_or_slow_request():
    """验证缺少根节点的记录组状态和请求耗时保持未知，但仍可呈现观测步骤耗时。"""
    row = generation('history', parentObservationId='outside-window',
                     startTime='2026-10-01T00:00:00Z', endTime='2026-10-01T00:00:02Z',
                     usageDetails={'total': 5}, metadata={})
    with patch.object(c, 'read_rows', return_value=([row], False, None)):
        overview = c.query(kind='overview', source='other', limit=10)
        listing = c.query(kind='traces', source='other', limit=10)
    assert overview['coverage']['matched_traces'] == listing['data']['total'] == 1
    assert overview['data']['counts']['roots'] == 0
    assert overview['data']['duration']['samples'] == 0
    assert overview['data']['slow_items']['requests'] == []
    assert overview['data']['slow_items']['steps'][0]['observation_id'] == 'history'
    assert listing['data']['items'][0]['duration_ms'] is None
    assert listing['data']['items'][0]['status'] == 'unknown'


def test_usage_insights_require_verified_totals_even_when_all_costs_missing():
    """验证用量洞察只依据经过验证的总量，忽略巨大历史值并保留明确零值的模型。"""
    high_model, low_model, unknown_model, zero_model = (
        'verified-high-model', 'verified-low-model', 'unverified-large-model', 'verified-zero-model')
    high = generation('high', 'cost_bucket_intent_classification',
                      model=high_model, usageDetails={'input': 0, 'output': 4, 'total': 4})
    low = generation('low', model=low_model, usageDetails={'input': 0, 'output': 2, 'total': 2})
    history = generation('history', model=unknown_model, usageDetails={'total': 999}, metadata={})
    unknown = c.insights([], [history], False)
    known = c.insights([], [high, low, history], False)
    zero = c.insights([], [generation('zero', model=zero_model,
                                      usageDetails={'input': 0, 'output': 0, 'total': 0})], False)
    assert any(high_model in fact for fact in known['facts'])
    assert not any(low_model in fact or unknown_model in fact for fact in known['facts'])
    assert not any(unknown_model in fact for fact in unknown['facts'])
    assert any(zero_model in fact for fact in zero['facts'])
    assert set(known) == set(zero) == {'facts', 'limitations'}
    assert c.tokens([high, low, history])['total'] == 6
    assert c.data_quality([high, low, history])['cost_missing'] == 3
