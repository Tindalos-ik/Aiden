/** 客户与员工共用的应用窗口、账号栏和依角色展示的导航。 */
import { useState, type ReactNode } from 'react';
import { Button, Drawer, Tooltip } from 'antd';
import { AppstoreOutlined, BarChartOutlined, CustomerServiceOutlined, DatabaseOutlined, ExperimentOutlined, FileSearchOutlined, MenuFoldOutlined, MenuOutlined, MenuUnfoldOutlined, RadarChartOutlined, SolutionOutlined } from '@ant-design/icons';
import { Link, useLocation } from 'react-router-dom';
import type { Actor, Role } from '../types';
import { Brand, PageHeader } from './Common';

const navigation: Record<Role, { title: string; items: { path: string; label: string; icon: ReactNode }[] }[]> = {
  user: [{ title: '客户服务', items: [
    { path: '/app', label: '服务总览', icon: <AppstoreOutlined /> },
    { path: '/app/service', label: '售后与工单', icon: <SolutionOutlined /> },
  ] }],
  staff: [
    { title: '客户服务', items: [
      { path: '/staff', label: '客服工作台', icon: <CustomerServiceOutlined /> },
      { path: '/staff/service', label: '售后与工单', icon: <SolutionOutlined /> },
    ] },
    { title: '知识运营', items: [
      { path: '/staff/rag', label: 'RAG 建库', icon: <DatabaseOutlined /> },
      { path: '/staff/reviews', label: '问题审核', icon: <FileSearchOutlined /> },
      { path: '/staff/evals', label: 'RAG 评估', icon: <ExperimentOutlined /> },
    ] },
    { title: '分析观测', items: [
      { path: '/staff/topics', label: '主题分类器', icon: <RadarChartOutlined /> },
      { path: '/staff/observability', label: '观测与用量', icon: <BarChartOutlined /> },
    ] },
  ],
};

type NavigationProps = { role: Role; selectedPath: string; compact?: boolean; onSelect?: () => void };

/** role 决定可见入口，selectedPath 标记当前栏目，compact 控制图标模式，onSelect 关闭移动端抽屉。 */
function WorkspaceNavigation({ role, selectedPath, compact, onSelect }: NavigationProps) {
  return <nav className={`workspace-nav${compact ? ' workspace-nav-compact' : ''}`} aria-label={role === 'staff' ? '员工功能导航' : '客户服务导航'}>
    {navigation[role].map((group) => <div className="rail-group" key={group.title}>
      <div className="rail-group-title">{group.title}</div>
      {group.items.map((item) => <Tooltip key={item.path} title={compact ? item.label : undefined} placement="right">
        <Link to={item.path} className="rail-link" aria-label={item.label} aria-current={selectedPath === item.path ? 'page' : undefined} onClick={onSelect}>
          {item.icon}<span className="rail-link-label">{item.label}</span>
        </Link>
      </Tooltip>)}
    </div>)}
  </nav>;
}

/** actor 为已登录身份，primary 放置真实操作，className 控制正文布局，children 为页面正文。 */
export function WorkspaceLayout({ actor, primary, className = '', children }: { actor: Actor; primary?: ReactNode; className?: string; children: ReactNode }) {
  const { pathname } = useLocation();
  const [collapsed, setCollapsed] = useState(false);
  const [navigationOpen, setNavigationOpen] = useState(false);
  const items = navigation[actor.role].flatMap((group) => group.items);
  const home = items[0];
  const current = items.find(({ path }) => path === pathname);
  const context = actor.role === 'staff' ? '员工中心' : '客户中心';
  const sectionLabel = current?.label ?? (actor.role === 'staff' ? '人工会话' : '会话详情');
  const selectedPath = current?.path ?? home.path;
  return <div className={`app-frame${collapsed ? ' app-frame-compact' : ''} ${className}`}>
    <aside className="workspace-rail">
      <Link to={home.path} className="rail-brand" aria-label="Aiden 工作台首页"><Brand compact={collapsed} /></Link>
      {primary && <div className="rail-primary">{primary}</div>}
      <WorkspaceNavigation role={actor.role} compact={collapsed} selectedPath={selectedPath} />
      <div className="rail-footer">
        <Tooltip title={collapsed ? '展开导航' : '折叠导航'} placement="right"><Button type="text" icon={collapsed ? <MenuUnfoldOutlined /> : <MenuFoldOutlined />} aria-label={collapsed ? '展开导航' : '折叠导航'} onClick={() => setCollapsed((value) => !value)}><span className="rail-footer-label">折叠导航</span></Button></Tooltip>
      </div>
    </aside>
    <div className="frame-main">
      <PageHeader actor={actor} context={context} sectionLabel={sectionLabel} navigationToggle={<Button className="rail-toggle" type="text" icon={<MenuOutlined />} aria-label="打开功能导航" aria-expanded={navigationOpen} onClick={() => setNavigationOpen(true)} />} />
      <div className="frame-view">{children}</div>
    </div>
    <Drawer rootClassName="workspace-navigation-drawer" title={<Brand />} placement="left" width="min(300px, 100vw)" open={navigationOpen} onClose={() => setNavigationOpen(false)}>
      {primary && <div className="rail-primary" onClick={() => setNavigationOpen(false)}>{primary}</div>}
      <WorkspaceNavigation role={actor.role} selectedPath={selectedPath} onSelect={() => setNavigationOpen(false)} />
    </Drawer>
  </div>;
}
