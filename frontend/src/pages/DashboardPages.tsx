/** 用户服务总览和员工工作台：展示业务接口返回的指标及最近会话。 */
import { useState, type ReactNode } from 'react';
import { Alert, Button, Spin } from 'antd';
import {
  AppstoreOutlined, ArrowDownOutlined, ArrowRightOutlined, CheckCircleOutlined,
  ClockCircleOutlined, CustomerServiceOutlined, FileTextOutlined, MessageOutlined,
  PlusOutlined, ShoppingOutlined, SolutionOutlined,
} from '@ant-design/icons';
import { useQuery, type UseQueryResult } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import { api, apiMode } from '../api';
import { StatusPill } from '../components/Common';
import { StaffLayout } from '../components/StaffLayout';
import { SupportArtwork } from '../components/SupportArtwork';
import { WorkspaceLayout } from '../components/WorkspaceLayout';
import { useCreateConversation } from '../components/useCreateConversation';
import type { Conversation, Role } from '../types';
import '../dashboard.css';

const dateTime = new Intl.DateTimeFormat('zh-CN', { dateStyle: 'medium', timeStyle: 'short' });
const recentLimit = 6;
const queueFilters = [
  { key: 'all', label: '全部' },
  { key: 'waiting', label: '待接入' },
  { key: 'staff', label: '服务中' },
  { key: 'closed', label: '已结束' },
] as const;
type QueueFilter = typeof queueFilters[number]['key'];

type MetricProps = {
  tone: 'yellow' | 'violet' | 'rose' | 'lavender';
  icon: ReactNode;
  label: string;
  detail: string;
  value: number | '读取中' | '读取失败';
  href?: string;
  retry?: () => void;
};

/** 从 query 的成功结果计算条数；query 是业务列表的查询状态。 */
function metricCount(query: Pick<UseQueryResult<readonly unknown[]>, 'isError' | 'data'>): MetricProps['value'] {
  if (query.isError) return '读取失败';
  return query.data === undefined ? '读取中' : query.data.length;
}

/** 呈现首页欢迎区；eyebrow 是栏目名，title 是问候词，description 和 action 引导下一步。 */
function DashboardHero({ eyebrow, title, description, action }: { eyebrow: string; title: string; description: string; action: ReactNode }) {
  return <header className="dashboard-hero">
    <div className="dashboard-hero-copy">
      <p className="dashboard-eyebrow"><span aria-hidden="true" />{eyebrow}</p>
      <h1>{title}</h1>
      <p className="dashboard-hero-description">{description}</p>
      {action}
    </div>
    <SupportArtwork className="dashboard-artwork" />
  </header>;
}

/** 展示单项指标；tone、icon 控制样式，label、detail 解释 value，href 或 retry 提供入口。 */
function DashboardMetric({ tone, icon, label, detail, value, href, retry }: MetricProps) {
  const className = `dashboard-metric dashboard-metric-${tone}`;
  const content = <>
    <div className="dashboard-metric-head"><span>{label}</span><span className="dashboard-metric-icon" aria-hidden="true">{icon}</span></div>
    <strong className={typeof value === 'number' ? 'dashboard-metric-number' : 'dashboard-metric-state'}>{value}</strong>
    <span className="dashboard-metric-detail">{detail}</span>
  </>;
  return <li>
    {href && value !== '读取失败'
      ? <Link className={className} to={href}>{content}</Link>
      : <div className={className}>{content}{value === '读取失败' && retry && <button className="dashboard-metric-retry" type="button" onClick={retry}>重试{label}</button>}</div>}
  </li>;
}

type RecentConversationsProps = {
  role: Role;
  query: UseQueryResult<Conversation[]>;
  filter?: QueueFilter;
  tools?: ReactNode;
};

/** 列出 query 返回的最近会话；role 决定详情路由，filter 筛选员工队列，tools 放置筛选操作。 */
function RecentConversations({ role, query, filter = 'all', tools }: RecentConversationsProps) {
  const [expanded, setExpanded] = useState(false);
  const staff = role === 'staff';
  const sectionId = staff ? 'staff-conversations' : 'user-conversations';
  const entries = filter === 'all' ? query.data : query.data?.filter((item) => item.status === filter);
  const visible = expanded ? entries : entries?.slice(0, recentLimit);

  return <section className="dashboard-conversations" id={sectionId} aria-labelledby={`${sectionId}-heading`}>
    <div className="dashboard-conversations-heading">
      <div>
        <h2 id={`${sectionId}-heading`}>{staff ? '最近人工会话' : '最近会话'}</h2>
        <p>{staff ? '包括全部待接入会话，以及由你接入或结束的会话。' : '按更新时间排列，打开会话查看完整记录。'}</p>
      </div>
      {tools}
    </div>
    {query.isError ? <Alert className="dashboard-list-alert" type="error" showIcon message="会话加载失败"
      description={query.error.message} action={<Button size="small" onClick={() => void query.refetch()}>重试</Button>} />
      : query.isPending ? <div className="dashboard-list-state" role="status"><Spin size="small" /> 正在读取会话…</div>
      : !entries?.length ? <div className="dashboard-list-state">
        <MessageOutlined aria-hidden="true" />
        {staff ? (filter === 'all' ? '暂无人工会话。' : '此状态下暂无会话。') : '暂无会话，可新建会话开始咨询。'}
      </div>
      : <>
        <ul className="dashboard-conversation-list">
          {visible?.map((item) => <li key={item.id}>
            <Link className="dashboard-conversation-link" to={`/${staff ? 'staff' : 'app'}/${encodeURIComponent(item.id)}`}>
              <span className="dashboard-conversation-icon" aria-hidden="true"><MessageOutlined /></span>
              <span className="dashboard-conversation-copy">
                <span className="dashboard-conversation-title">{item.subject}</span>
                {(staff && item.userName || item.lastMessagePreview) && <span className="dashboard-conversation-preview">
                  {staff && item.userName && <>{item.userName}{item.lastMessagePreview && ' · '}</>}{item.lastMessagePreview}
                </span>}
              </span>
              <StatusPill status={item.status} />
              <time dateTime={item.updatedAt}>{dateTime.format(new Date(item.updatedAt))}</time>
              <ArrowRightOutlined className="dashboard-conversation-arrow" aria-hidden="true" />
            </Link>
          </li>)}
        </ul>
        {entries.length > recentLimit && <div className="dashboard-list-footer">
          <Button type="link" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>{expanded ? '收起列表' : `查看全部 ${entries.length} 条会话`}</Button>
        </div>}
      </>}
  </section>;
}

/** 显示当前用户的会话、订单、售后和工单；身份来自共享查询，无需 props。 */
export function UserDashboard() {
  const { data: actor } = useQuery({ queryKey: ['me'], queryFn: api.me, staleTime: Infinity });
  const enabled = actor?.role === 'user';
  const conversations = useQuery({ queryKey: ['conversations'], queryFn: api.listConversations, enabled });
  const orders = useQuery({ queryKey: ['service-orders'], queryFn: api.listServiceOrders, enabled });
  const afterSales = useQuery({ queryKey: ['after-sales'], queryFn: api.listAfterSales, enabled });
  const tickets = useQuery({ queryKey: ['tickets'], queryFn: api.listTickets, enabled });
  const create = useCreateConversation();
  if (actor?.role !== 'user') return null;

  return <WorkspaceLayout actor={actor} primary={<Button type="primary" aria-label="新建会话" icon={<PlusOutlined />} loading={create.isPending} onClick={() => create.mutate()}><span className="rail-primary-label">新建会话</span></Button>}>
    <main className="aiden-dashboard">
      <DashboardHero eyebrow="客户服务总览" title={`你好，${actor.name}`} description="查看会话与服务记录，或发起新的咨询。"
        action={<Button className="dashboard-hero-action" icon={<PlusOutlined />} loading={create.isPending} onClick={() => create.mutate()}>新建会话</Button>} />
      <ul className="dashboard-metrics" aria-label="我的服务指标">
        <DashboardMetric tone="yellow" icon={<MessageOutlined />} label="我的会话" detail="当前账号的会话记录" value={metricCount(conversations)} />
        <DashboardMetric tone="violet" icon={<ShoppingOutlined />} label="订单记录" detail="最近至多 100 笔" value={metricCount(orders)} href="/app/service" retry={() => void orders.refetch()} />
        <DashboardMetric tone="rose" icon={<SolutionOutlined />} label="售后申请" detail="最近至多 100 条" value={metricCount(afterSales)} href="/app/service?tab=applications" retry={() => void afterSales.refetch()} />
        <DashboardMetric tone="lavender" icon={<FileTextOutlined />} label="服务工单" detail="最近至多 100 张" value={metricCount(tickets)} href="/app/service?tab=tickets" retry={() => void tickets.refetch()} />
      </ul>
      <RecentConversations role="user" query={conversations} />
    </main>
  </WorkspaceLayout>;
}

/** 显示当前员工可访问的人工队列；身份来自共享查询，无需 props。 */
export function StaffDashboard() {
  const { data: actor } = useQuery({ queryKey: ['me'], queryFn: api.me, staleTime: Infinity });
  const queue = useQuery({ queryKey: ['staff-queue'], queryFn: api.listQueue, enabled: actor?.role === 'staff', refetchInterval: apiMode === 'remote' ? 3_000 : false });
  const [filter, setFilter] = useState<QueueFilter>('all');
  if (actor?.role !== 'staff') return null;

  /** 计算 status 指定的队列分类数量；队列失败或未返回时保留查询状态。 */
  function countByStatus(status: Exclude<QueueFilter, 'all'>): MetricProps['value'] {
    if (queue.isError) return '读取失败';
    return queue.data?.filter((item) => item.status === status).length ?? '读取中';
  }

  return <StaffLayout actor={actor} primary={<a className="rail-primary-link" href="#staff-conversations" aria-label="查看服务队列"><ArrowDownOutlined /><span>服务队列</span></a>}>
    <main className="aiden-dashboard">
      <DashboardHero eyebrow="员工工作台" title={`你好，${actor.name}`} description="查看待接入会话，继续处理由你接入的人工服务。"
        action={<Link className="dashboard-hero-action" to="/staff/service"><SolutionOutlined aria-hidden="true" /> 售后与工单</Link>} />
      <ul className="dashboard-metrics" aria-label="人工队列指标">
        <DashboardMetric tone="yellow" icon={<ClockCircleOutlined />} label="待接入" detail="等待分配的人工会话" value={countByStatus('waiting')} />
        <DashboardMetric tone="violet" icon={<CustomerServiceOutlined />} label="服务中" detail="由你接入的进行中会话" value={countByStatus('staff')} />
        <DashboardMetric tone="rose" icon={<CheckCircleOutlined />} label="已结束" detail="由你接入的已结束会话" value={countByStatus('closed')} />
        <DashboardMetric tone="lavender" icon={<AppstoreOutlined />} label="全部" detail="当前账号可见的人工会话" value={metricCount(queue)} />
      </ul>
      <RecentConversations role="staff" query={queue} filter={filter} tools={<div className="dashboard-filters" role="group" aria-label="按会话状态筛选">
        {queueFilters.map(({ key, label }) => <button key={key} type="button" aria-pressed={key === filter} onClick={() => setFilter(key)}>{label}</button>)}
      </div>} />
    </main>
  </StaffLayout>;
}
