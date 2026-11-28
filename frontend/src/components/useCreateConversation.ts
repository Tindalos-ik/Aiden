/** 新建客服会话的真实请求及路由跳转。 */
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { message } from 'antd';
import { useNavigate } from 'react-router-dom';
import { api } from '../api';
import type { Conversation } from '../types';

/** onCreated 在会话创建成功后调用，用于关闭当前会话抽屉。 */
export function useCreateConversation(onCreated?: () => void) {
  const client = useQueryClient();
  const navigate = useNavigate();
  return useMutation({
    mutationFn: api.createConversation,
    onSuccess: (created) => {
      client.setQueryData<Conversation[]>(['conversations'], (items = []) => [created, ...items.filter(({ id }) => id !== created.id)]);
      void client.invalidateQueries({ queryKey: ['conversations'] });
      onCreated?.();
      navigate(`/app/${created.id}`);
    },
    onError: (error) => message.error(error instanceof Error ? error.message : '无法新建会话'),
  });
}
