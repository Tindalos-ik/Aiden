/** 为员工功能提供统一窗口和默认服务队列入口。 */
import { ArrowRightOutlined } from '@ant-design/icons';
import type { ReactNode } from 'react';
import { Link } from 'react-router-dom';
import type { Actor } from '../types';
import { WorkspaceLayout } from './WorkspaceLayout';

/** actor 为当前员工，children 为页面正文，primary 为可替换的主要操作。 */
export function StaffLayout({ actor, children, className, primary }: { actor: Actor; children: ReactNode; className?: string; primary?: ReactNode }) {
  return <WorkspaceLayout actor={actor} className={`staff-layout ${className ?? ''}`} primary={primary ?? <Link className="rail-primary-link" to="/staff" aria-label="返回服务队列"><ArrowRightOutlined /><span>服务队列</span></Link>}>
    {children}
  </WorkspaceLayout>;
}
