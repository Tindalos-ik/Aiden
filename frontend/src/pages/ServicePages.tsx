/** 用户售后、工单进度以及员工审核和处理。 */
import { useEffect, useRef, useState } from 'react';
import { Alert, Button, Card, Checkbox, Drawer, Empty, Input, Select, Space, Spin, Table, Tabs, Tag, Typography, message } from 'antd';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useSearchParams } from 'react-router-dom';
import { api, apiMode } from '../api';
import { PlusOutlined } from '@ant-design/icons';
import { WorkspaceLayout } from '../components/WorkspaceLayout';
import { useCreateConversation } from '../components/useCreateConversation';
import { StaffLayout } from '../components/StaffLayout';
import type { AfterSaleApplication, AfterSalePreview, ServiceProduct, ServiceTicket, SubmitAfterSaleInput } from '../types';

const requestText: Record<string, string> = { refund: '退款', return: '退货', exchange: '换货' };
const requestStatus: Record<string, string> = { pending: '待审核', approved: '审核通过，待处理', rejected: '已驳回', processing: '处理中', awaiting_external_refund: '待外部支付退款', completed: '已完成', cancelled: '已取消' };
const ticketStatus: Record<string, string> = { open: '待接单', in_progress: '处理中', resolved: '待关闭', closed: '已关闭' };

function ErrorLine({ error }: { error: unknown }) {
  return error ? <Alert type="error" showIcon message={error instanceof Error ? error.message : '操作失败'} style={{ margin: '12px 0' }} /> : null;
}

function ProductSummary({ products, title, emptyText }: { products: ServiceProduct[]; title: string; emptyText: string }) {
  return <section className="service-product-summary" aria-label={title}>
    <Typography.Text type="secondary">{title} · 下单时商品信息</Typography.Text>
    {products.length ? <ul className="service-product-list">{products.map((product) => {
      const specification = Object.entries(product.specification ?? {}).map(([key, value]) =>
        `${key}：${typeof value === 'object' ? JSON.stringify(value) : String(value)}`).join(' · ');
      return <li className="service-product-item" key={product.id}>
        <span className="service-product-thumb" aria-hidden="true">{product.name.slice(0, 1)}</span>
        <div className="service-product-details">
          <Typography.Text strong>{product.name}</Typography.Text>
          {(product.skuName || specification) && <Typography.Text type="secondary">{[product.skuName, specification].filter(Boolean).join(' · ')}</Typography.Text>}
        </div>
        <div className="service-product-amount">
          <Typography.Text>数量 × {product.quantity}</Typography.Text>
          <Typography.Text type="secondary">商品金额 ¥{product.lineTotal}</Typography.Text>
        </div>
      </li>;
    })}</ul> : <p className="service-product-empty"><Typography.Text type="secondary">{emptyText}</Typography.Text></p>}
  </section>;
}

function ApplicationCard({ row, action }: { row: AfterSaleApplication; action?: React.ReactNode }) {
  return <Card className="service-record-card" size="small" style={{ marginBottom: 12 }} title={<Space wrap><b>{row.requestNo}</b><Tag>{requestText[row.requestType]}</Tag><Tag color="blue">{requestStatus[row.status]}</Tag></Space>} extra={action}>
    <p><Typography.Text type="secondary">订单号：</Typography.Text>{row.orderNo ?? '暂无订单信息'}</p>
    <ProductSummary products={row.products} title={row.orderItemId ? '申请商品' : '订单商品（未指定具体商品）'} emptyText="暂无对应商品信息。" />
    <p style={{ whiteSpace: 'pre-wrap' }}><Typography.Text strong>申请原因：</Typography.Text>{row.reason}</p>
    {row.policyName && <p>提交依据：{row.policyName}</p>}
    {row.policyEvidence && <p style={{ whiteSpace: 'pre-wrap' }}>政策证据：{row.policyEvidence}</p>}
    {row.decisionNote && <p>处理说明：{row.decisionNote}</p>}
    <Typography.Text type="secondary">提交：{new Date(row.createdAt).toLocaleString('zh-CN')} {row.reviewedAt && `· 审核：${new Date(row.reviewedAt).toLocaleString('zh-CN')}`}</Typography.Text>
    {row.requestType === 'refund' && <Typography.Paragraph type="secondary" style={{ marginTop: 10, marginBottom: 0 }}>退款到账请以支付账户记录为准。</Typography.Paragraph>}
  </Card>;
}

function TicketCard({ row, action }: { row: ServiceTicket; action?: React.ReactNode }) {
  const status = ticketStatus[row.status] ?? row.status;
  return <Card className="service-record-card" size="small" style={{ marginBottom: 12 }} title={<span style={{ overflowWrap: 'anywhere' }}>{row.ticketNo}</span>} extra={action}>
    <p><Typography.Text strong>当前状态：</Typography.Text><Tag color={row.status === 'closed' ? 'default' : row.status === 'open' ? 'gold' : 'blue'}>{status}</Tag></p>
    {row.orderNo && <p><Typography.Text type="secondary">订单号：</Typography.Text>{row.orderNo}</p>}
    {row.afterSaleRequestId && <p><Typography.Text type="secondary">关联售后申请：</Typography.Text>{row.afterSaleRequestNo ?? row.afterSaleRequestId}</p>}
    <ProductSummary products={row.products} title="关联订单商品" emptyText={row.afterSaleRequestId ? '关联申请暂无商品信息。' : '未关联商品：此工单尚未关联售后申请。'} />
    <p style={{ whiteSpace: 'pre-wrap' }}><Typography.Text strong>问题描述：</Typography.Text>{row.description}</p>
    {row.resolutionNote && <p>处理结果：{row.resolutionNote}</p>}
    <Typography.Text type="secondary">创建：{new Date(row.createdAt).toLocaleString('zh-CN')}</Typography.Text>
  </Card>;
}

export function UserServicePage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const selectedTab = searchParams.get('tab');
  const activeTab = selectedTab === 'applications' || selectedTab === 'tickets' ? selectedTab : 'submit';
  const createConversation = useCreateConversation();
  const requestedOrderNo = searchParams.get('orderNo')?.trim() ?? '';
  const requestedType = searchParams.get('requestType');
  const requestedReason = searchParams.get('reason') ?? '';
  const validRequestType = requestedType === 'refund' || requestedType === 'return' || requestedType === 'exchange' ? requestedType : null;
  const client = useQueryClient();
  const actor = useQuery({ queryKey: ['me'], queryFn: api.me });
  const orders = useQuery({ queryKey: ['service-orders'], queryFn: api.listServiceOrders });
  const applications = useQuery({ queryKey: ['after-sales'], queryFn: api.listAfterSales });
  const tickets = useQuery({ queryKey: ['tickets'], queryFn: api.listTickets });
  const [orderNo, setOrderNo] = useState(requestedOrderNo);
  const [kind, setKind] = useState<SubmitAfterSaleInput['requestType']>(validRequestType ?? 'refund');
  const [preview, setPreview] = useState<AfterSalePreview | null>(null);
  const [itemId, setItemId] = useState('');
  const [policyId, setPolicyId] = useState('');
  const [reason, setReason] = useState(requestedReason);
  const [sourceTicketNo, setSourceTicketNo] = useState('');
  const [confirmed, setConfirmed] = useState(false);
  const [submissionKey, setSubmissionKey] = useState(() => crypto.randomUUID());
  const preserveSelectionRef = useRef(false);
  const previewSequence = useRef(0);
  const previewMutation = useMutation({
    mutationFn: ({ targetOrderNo, targetKind }: { targetOrderNo: string; targetKind: SubmitAfterSaleInput['requestType']; sequence: number }) => api.previewAfterSale(targetOrderNo, targetKind),
    onSuccess: (result, variables) => {
      if (variables.sequence !== previewSequence.current) return;
      const refreshingConflict = preserveSelectionRef.current;
      setPreview(result);
      setItemId((current) => refreshingConflict && result.items.some((item) => item.id === current) ? current : result.items.length === 1 ? result.items[0].id : '');
      setPolicyId((current) => refreshingConflict && result.policies.some((policy) => policy.id === current) ? current : result.policies.length === 1 ? result.policies[0].id : '');
      preserveSelectionRef.current = false;
      setConfirmed(false);
      if (refreshingConflict) message.info('当前售后政策已重新核对，请重新确认后再提交。');
    },
  });
  const requestPreview = (targetOrderNo: string, targetKind: SubmitAfterSaleInput['requestType']) => {
    setConfirmed(false);
    setPreview(null);
    previewMutation.mutate({ targetOrderNo, targetKind, sequence: ++previewSequence.current });
  };
  useEffect(() => {
    previewSequence.current += 1;
    setOrderNo(requestedOrderNo);
    setKind(validRequestType ?? 'refund');
    setReason(requestedReason);
    setPreview(null);
    setItemId('');
    setPolicyId('');
    setConfirmed(false);
    preserveSelectionRef.current = false;
    if (requestedOrderNo && validRequestType) requestPreview(requestedOrderNo, validRequestType);
  }, [requestedOrderNo, requestedType, requestedReason]);
  const selectedPolicy = preview?.policies.find((policy) => policy.id === policyId);
  const submit = useMutation({
    mutationFn: () => api.submitAfterSale({ orderNo, orderItemId: itemId, requestType: kind,
      reason: reason.trim(), policyReference: policyId, policySnapshot: selectedPolicy!.snapshot, submissionKey, confirmed,
      sourceTicketNo: sourceTicketNo || undefined }),
    onSuccess: async (row) => {
      message.success(row.alreadyExists ? `已有申请 ${row.requestNo}` : `已提交申请 ${row.requestNo}`);
      setSubmissionKey(crypto.randomUUID()); setConfirmed(false); setReason(''); setPreview(null);
      await Promise.all([client.invalidateQueries({ queryKey: ['after-sales'] }), client.invalidateQueries({ queryKey: ['tickets'] })]);
    },
    onError: (error) => {
      if (typeof error === 'object' && error !== null && 'status' in error && error.status === 409) {
        setConfirmed(false);
        preserveSelectionRef.current = true;
        requestPreview(orderNo, kind);
        message.warning('提交条件冲突，正在重新核对政策，请等待并重新确认。');
      }
    },
  });
  const cancel = useMutation({
    mutationFn: api.cancelAfterSale,
    onSuccess: async () => { message.success('申请已取消'); await client.invalidateQueries({ queryKey: ['after-sales'] }); },
  });
  if (!actor.data) return <Spin />;
  return <WorkspaceLayout actor={actor.data} primary={<Button type="primary" aria-label="新建会话" icon={<PlusOutlined />} loading={createConversation.isPending} onClick={() => createConversation.mutate()}><span className="rail-primary-label">新建会话</span></Button>}><main className="user-service-page">
    <Typography.Title level={2}>我的售后与工单</Typography.Title>
    <Typography.Paragraph type="secondary">提交售后申请，查看本人申请与工单的处理进度。</Typography.Paragraph>
    <Tabs activeKey={activeTab} onChange={(tab) => setSearchParams((current) => { const next = new URLSearchParams(current); if (tab === 'submit') next.delete('tab'); else next.set('tab', tab); return next; }, { replace: true })} items={[
      { key: 'submit', label: '提交售后申请', children: <Card title="申请退款、退货或换货">
        <Space wrap className="service-order-controls">
          <Select disabled={submit.isPending} aria-label="选择本人订单" placeholder="选择本人订单" className="service-order-select" value={orderNo || undefined} options={(orders.data ?? []).map((row) => ({ label: `${row.orderNo} · ${row.items.map((item) => item.name).join('、')}`, value: row.orderNo }))} onChange={(value) => { previewSequence.current += 1; setOrderNo(value); setPreview(null); setConfirmed(false); }} />
          <Select disabled={submit.isPending} value={kind} style={{ width: 110 }} options={Object.entries(requestText).map(([value, label]) => ({ value, label }))} onChange={(value) => { previewSequence.current += 1; setKind(value); setPreview(null); setConfirmed(false); }} />
          <Button loading={previewMutation.isPending} disabled={!orderNo || submit.isPending} onClick={() => requestPreview(orderNo, kind)}>核对订单与政策</Button>
        </Space><ErrorLine error={orders.error ?? previewMutation.error} />
        {preview && <>
          <p>订单状态：{preview.orderStatus}。请选择本次申请涉及的商品：</p>
          <Select disabled={submit.isPending} style={{ width: '100%', marginBottom: 12 }} placeholder="选择商品" value={itemId || undefined} options={preview.items.map((item) => ({ value: item.id, label: `${item.name} × ${item.quantity} · ¥${item.lineTotal}` }))} onChange={(value) => { setItemId(value); setConfirmed(false); }} />
          <p>适用政策：</p>
          {!preview.policies.length && <Alert type="warning" showIcon message="暂无有效售后政策，请联系人工客服协助申请。" />}
          {preview.policies.map((policy) => <Card size="small" key={policy.id} style={{ marginBottom: 10 }}><Checkbox disabled={submit.isPending} checked={policyId === policy.id} onChange={() => { setPolicyId(policy.id); setConfirmed(false); }}>{policy.name}（{policy.version}）</Checkbox><p style={{ whiteSpace: 'pre-wrap', marginTop: 8 }}>{policy.content}</p></Card>)}
          <Input.TextArea disabled={submit.isPending} rows={3} value={reason} onChange={(event) => { setReason(event.target.value); setConfirmed(false); }} placeholder="请说明申请原因和商品问题" maxLength={2000} style={{ marginBottom: 12 }} />
          {(tickets.data ?? []).some((item) => !item.afterSaleRequestId) && <Select disabled={submit.isPending} allowClear placeholder="可选：关联已有工单" style={{ width: '100%', marginBottom: 12 }} value={sourceTicketNo || undefined} options={(tickets.data ?? []).filter((item) => !item.afterSaleRequestId).map((item) => ({ value: item.ticketNo, label: `${item.ticketNo} · ${item.description}` }))} onChange={(value) => setSourceTicketNo(value ?? '')} />}
          <Checkbox disabled={submit.isPending} checked={confirmed} onChange={(event) => setConfirmed(event.target.checked)}>我已核对订单、商品和政策，确认提交正式售后申请供员工审核。</Checkbox>
          <div style={{ marginTop: 14 }}><Button type="primary" loading={submit.isPending} disabled={submit.isPending || previewMutation.isPending || !preview || !selectedPolicy || !itemId || !reason.trim() || !confirmed} onClick={() => submit.mutate()}>提交申请</Button></div>
          <ErrorLine error={submit.error} />
        </>}
      </Card> },
      { key: 'applications', label: '申请进度', children: <><ErrorLine error={applications.error ?? cancel.error} />{(applications.data ?? []).length ? applications.data!.map((row) => <ApplicationCard key={row.id} row={row} action={['pending', 'approved'].includes(row.status) && <Button size="small" danger loading={cancel.isPending} onClick={() => cancel.mutate(row.id)}>取消申请</Button>} />) : <Empty description="暂无售后申请" />}</> },
      { key: 'tickets', label: '工单进度', children: <><ErrorLine error={tickets.error} />{(tickets.data ?? []).length ? tickets.data!.map((row) => <TicketCard key={row.id} row={row} />) : <Empty description="暂无工单；投诉或异常问题可在会话中请求登记。" />}</> },
    ]} />
  </main></WorkspaceLayout>;
}

export function StaffServicePage() {
  const client = useQueryClient();
  const actor = useQuery({ queryKey: ['me'], queryFn: api.me });
  const applications = useQuery({ queryKey: ['staff-after-sales'], queryFn: api.listStaffAfterSales, refetchInterval: apiMode === 'remote' ? 5000 : false });
  const tickets = useQuery({ queryKey: ['staff-tickets'], queryFn: api.listStaffTickets, refetchInterval: apiMode === 'remote' ? 5000 : false });
  const [notes, setNotes] = useState<Record<string, string>>({});
  const [links, setLinks] = useState<Record<string, string>>({});
  // 详情只保存记录标识，轮询后仍展示最新状态；草稿独立保存，关闭详情不会清空。
  const [detail, setDetail] = useState<{ kind: 'ticket' | 'application'; id: string } | null>(null);
  const selectedTicket = detail?.kind === 'ticket' ? tickets.data?.find((row) => row.id === detail.id) : undefined;
  const selectedApplication = detail?.kind === 'application' ? applications.data?.find((row) => row.id === detail.id) : undefined;
  const requestMutation = useMutation({ mutationFn: ({ id, status }: { id: string; status: string }) => api.transitionAfterSale(id, status, notes[id] ?? ''),
    onSuccess: async () => { message.success('申请状态已更新'); await client.invalidateQueries({ queryKey: ['staff-after-sales'] }); } });
  const ticketMutation = useMutation({ mutationFn: ({ id, status }: { id: string; status: string }) => api.transitionTicket(id, status, notes[id] ?? '', links[id] || undefined),
    onSuccess: async () => { message.success('工单状态已更新'); await client.invalidateQueries({ queryKey: ['staff-tickets'] }); } });
  if (!actor.data) return <Spin />;
  return <StaffLayout actor={actor.data}><main className="staff-service-page">
    <Typography.Title level={3}>售后与工单处理</Typography.Title>
    <Typography.Paragraph type="secondary">选择记录查看详情，填写处理说明后提交操作。</Typography.Paragraph>
    <ErrorLine error={requestMutation.error} />
    <ErrorLine error={ticketMutation.error} />
    <ErrorLine error={tickets.error} />
    <ErrorLine error={applications.error} />
    <Tabs items={[
      { key: 'tickets', label: `工单 ${tickets.data?.length ?? 0}`, children: <Table<ServiceTicket>
        size="small" rowKey="id" dataSource={tickets.data ?? []} loading={tickets.isLoading} scroll={{ x: 960 }}
        locale={{ emptyText: <Empty description="暂无工单" /> }}
        pagination={{ pageSize: 10, showSizeChanger: false, showTotal: (total) => `共 ${total} 条工单` }}
        columns={[
          { title: '工单编号', dataIndex: 'ticketNo', width: 180 },
          { title: '关联订单 / 申请', width: 220, render: (_, row) => <div><div>{row.orderNo ?? '暂无关联订单'}</div>{row.afterSaleRequestId && <Typography.Text type="secondary">{row.afterSaleRequestNo ?? row.afterSaleRequestId}</Typography.Text>}</div> },
          { title: '类型', dataIndex: 'issueType', width: 120 },
          { title: '状态', width: 110, render: (_, row) => <Tag color={row.status === 'closed' ? 'default' : row.status === 'open' ? 'gold' : 'blue'}>{ticketStatus[row.status] ?? row.status}</Tag> },
          { title: '创建时间', width: 180, render: (_, row) => new Date(row.createdAt).toLocaleString('zh-CN') },
          { title: '操作', width: 140, render: (_, row) => <Button size="small" onClick={() => setDetail({ kind: 'ticket', id: row.id })}>{row.status === 'closed' ? '查看详情' : '查看 / 处理'}</Button> },
        ]}
      /> },
      { key: 'applications', label: `售后申请 ${applications.data?.length ?? 0}`, children: <Table<AfterSaleApplication>
        size="small" rowKey="id" dataSource={applications.data ?? []} loading={applications.isLoading} scroll={{ x: 960 }}
        locale={{ emptyText: <Empty description="暂无售后申请" /> }}
        pagination={{ pageSize: 10, showSizeChanger: false, showTotal: (total) => `共 ${total} 条售后申请` }}
        columns={[
          { title: '申请编号', dataIndex: 'requestNo', width: 180 },
          { title: '关联订单', width: 200, render: (_, row) => row.orderNo ?? '暂无订单信息' },
          { title: '类型', width: 90, render: (_, row) => requestText[row.requestType] },
          { title: '状态', width: 170, render: (_, row) => <Tag color="blue">{requestStatus[row.status]}</Tag> },
          { title: '提交时间', width: 180, render: (_, row) => new Date(row.createdAt).toLocaleString('zh-CN') },
          { title: '操作', width: 140, render: (_, row) => <Button size="small" onClick={() => setDetail({ kind: 'application', id: row.id })}>{['pending', 'approved', 'processing'].includes(row.status) ? '查看 / 处理' : '查看详情'}</Button> },
        ]}
      /> },
    ]} />
    <Drawer title={detail?.kind === 'ticket' ? '工单详情与处理' : '售后申请详情与处理'} open={detail !== null} onClose={() => setDetail(null)} width="min(760px, 100vw)" className="staff-service-drawer">
      {detail?.kind === 'ticket' && <ErrorLine error={tickets.error} />}
      <ErrorLine error={applications.error} />
      <ErrorLine error={detail?.kind === 'ticket' ? ticketMutation.error : requestMutation.error} />
      {selectedTicket && <>
        <TicketCard row={selectedTicket} />
        <Typography.Paragraph type="secondary">问题类型：{selectedTicket.issueType}</Typography.Paragraph>
        {selectedTicket.status !== 'closed' && <Card size="small" title="工单处理">
          <Space direction="vertical" style={{ width: '100%' }} size="middle">
            <div><Typography.Text strong>处理说明</Typography.Text><Input.TextArea aria-label="工单处理说明" placeholder="处理说明；处理或关闭时必填" autoSize={{ minRows: 3, maxRows: 8 }} value={notes[selectedTicket.id] ?? ''} onChange={(event) => setNotes((current) => ({ ...current, [selectedTicket.id]: event.target.value }))} /></div>
            <div><Typography.Text strong>关联售后申请</Typography.Text><Select aria-label="关联同一用户的申请" allowClear placeholder="关联同一用户的申请" style={{ width: '100%' }} value={links[selectedTicket.id] || undefined} options={(applications.data ?? []).filter((app) => app.userId === selectedTicket.userId).map((app) => ({ value: app.id, label: app.requestNo }))} onChange={(value) => setLinks((current) => ({ ...current, [selectedTicket.id]: value ?? '' }))} /></div>
            <Space wrap>
              {selectedTicket.status === 'open' && <Button size="small" onClick={() => ticketMutation.mutate({ id: selectedTicket.id, status: 'in_progress' })}>接单</Button>}
              {selectedTicket.status === 'in_progress' && <Button size="small" onClick={() => ticketMutation.mutate({ id: selectedTicket.id, status: 'resolved' })}>标记已处理</Button>}
              {['in_progress', 'resolved'].includes(selectedTicket.status) && <Button size="small" onClick={() => ticketMutation.mutate({ id: selectedTicket.id, status: 'closed' })}>关闭</Button>}
            </Space>
          </Space>
        </Card>}
      </>}
      {selectedApplication && <>
        <ApplicationCard row={selectedApplication} />
        {['pending', 'approved', 'processing'].includes(selectedApplication.status) && <Card size="small" title="售后审核与处理">
          <Space direction="vertical" style={{ width: '100%' }} size="middle">
            <div><Typography.Text strong>审核或处理说明</Typography.Text><Input.TextArea aria-label="售后审核或处理说明" placeholder="审核或处理说明" autoSize={{ minRows: 3, maxRows: 8 }} value={notes[selectedApplication.id] ?? ''} onChange={(event) => setNotes((current) => ({ ...current, [selectedApplication.id]: event.target.value }))} /></div>
            <Space wrap>
              {selectedApplication.status === 'pending' && <><Button size="small" onClick={() => requestMutation.mutate({ id: selectedApplication.id, status: 'approved' })}>审核通过</Button><Button size="small" danger onClick={() => requestMutation.mutate({ id: selectedApplication.id, status: 'rejected' })}>驳回</Button></>}
              {selectedApplication.status === 'approved' && <Button size="small" onClick={() => requestMutation.mutate({ id: selectedApplication.id, status: selectedApplication.requestType === 'refund' ? 'awaiting_external_refund' : 'processing' })}>{selectedApplication.requestType === 'refund' ? '转待外部退款' : '开始处理'}</Button>}
              {selectedApplication.status === 'processing' && <Button size="small" onClick={() => requestMutation.mutate({ id: selectedApplication.id, status: 'completed' })}>处理完成</Button>}
            </Space>
          </Space>
        </Card>}
      </>}
      {detail && !selectedTicket && !selectedApplication && ((detail.kind === 'ticket' ? tickets.isLoading : applications.isLoading) ? <Spin /> : <Empty description="当前列表暂无此记录，请刷新后查看。" />)}
    </Drawer>
  </main></StaffLayout>;
}
