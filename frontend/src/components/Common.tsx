/** 品牌、账号栏、会话状态和连接提示。 */
import { useState, type ReactNode } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { useQueryClient } from '@tanstack/react-query';
import { Avatar, Dropdown, Modal, Tag, Typography, message } from 'antd';
import { CustomerServiceOutlined, DownOutlined, LogoutOutlined, ReloadOutlined, RobotOutlined } from '@ant-design/icons';
import { api, apiMode } from '../api';
import type { Actor, ConversationStatus } from '../types';

export function Brand({ compact = false }: { compact?: boolean }) {
  return <span className={`brand${compact ? ' brand-compact' : ''}`}><img className="brand-mark" src={`${import.meta.env.BASE_URL}aiden-mark.svg`} width="32" height="32" alt="" /><span className="brand-name">Aiden</span></span>;
}

export function ModePill() {
  return apiMode === 'mock'
    ? <Tag className="mode-tag mode-mock"><span className="mode-dot" />演示模式</Tag>
    : null;
}

export function StatusPill({ status }: { status: ConversationStatus }) {
  const map = {
    bot: { text: 'Aiden 服务中', cls: 'status-bot' },
    waiting: { text: '等待人工接入', cls: 'status-waiting' },
    staff: { text: '人工服务中', cls: 'status-staff' },
    closed: { text: '会话已结束', cls: 'status-closed' },
  } as const;
  return <Tag className={`status-tag ${map[status].cls}`}><span className="status-dot" />{map[status].text}</Tag>;
}

type PageHeaderProps = { actor: Actor; context?: string; sectionLabel?: string; navigationToggle?: ReactNode };

/** actor 为登录身份；context、sectionLabel 和 navigationToggle 由工作台窗口决定。 */
export function PageHeader({ actor, context, sectionLabel, navigationToggle }: PageHeaderProps) {
  const navigate = useNavigate();
  const location = useLocation();
  const queryClient = useQueryClient();
  const [busy, setBusy] = useState(false);
  const reset = () => Modal.confirm({
    title: '重置演示数据？',
    content: '将恢复初始示例会话和订单，当前演示产生的对话会被清除。',
    okText: '重置数据',
    cancelText: '取消',
    okButtonProps: { danger: true },
    onOk: async () => {
      setBusy(true);
      try { await api.resetDemoData(); await queryClient.invalidateQueries(); message.success('演示数据已恢复'); }
      catch (error) { message.error(error instanceof Error ? error.message : '重置失败'); }
      finally { setBusy(false); }
    },
  });
  const logout = async () => {
    try { await api.logout(); }
    catch (error) { message.error(error instanceof Error ? error.message : '退出失败'); return; }
    queryClient.clear();
    navigate('/login', { replace: true });
  };
  return <header className="app-topbar">
    <div className="topbar-left">{navigationToggle}{context ? <><span className="workspace-context">{context}</span><span className="workspace-separator" aria-hidden="true">/</span><span className="workspace-label">{sectionLabel}</span></> : <><Brand /><span className="workspace-label">智能订单客服</span></>}</div>
    <div className="topbar-right"><ModePill />
      {!context && actor.role === 'user' && <Link className="topbar-user-link" to={location.pathname === '/app/service' ? '/app' : '/app/service'}>{location.pathname === '/app/service' ? '返回会话' : '售后与工单'}</Link>}
      <Dropdown menu={{ items: [
        { key: 'identity', label: <span>{actor.name} · {actor.role === 'staff' ? '客服专员' : '普通用户'}</span>, disabled: true },
        ...(apiMode === 'mock' ? [{ key: 'reset', label: '重置演示数据', icon: <ReloadOutlined />, disabled: busy, onClick: reset }] : []),
        { key: 'logout', label: '退出登录', icon: <LogoutOutlined />, onClick: logout },
      ] }} trigger={['click']}>
        <button type="button" className="account-trigger" aria-label={`${actor.name}，打开账号菜单`}><Avatar size={30} className="account-avatar">{actor.name.slice(0, 1)}</Avatar><span className="account-name">{actor.name}</span><DownOutlined className="account-chevron" /></button>
      </Dropdown>
    </div>
  </header>;
}

export function SpinnerPage({ label = '正在连接工作台…' }: { label?: string }) {
  return <div className="full-screen-state"><div className="loading-orb"><RobotOutlined /></div><Typography.Text type="secondary">{label}</Typography.Text></div>;
}

export function RoleIcon({ staff = false }: { staff?: boolean }) {
  return staff ? <CustomerServiceOutlined /> : <RobotOutlined />;
}
