/** 装载应用及全局中文主题。 */
import React from 'react';
import ReactDOM from 'react-dom/client';
import { ConfigProvider } from 'antd';
import zhCN from 'antd/locale/zh_CN';
import App from './App';
import './styles.css';
import './frame.css';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <ConfigProvider locale={zhCN} theme={{
      token: {
        colorPrimary: '#583890',
        colorInfo: '#583890',
        colorSuccess: '#22765f',
        colorWarning: '#965f12',
        colorError: '#b64260',
        colorText: '#241b32',
        colorTextSecondary: '#625a6f',
        colorBorder: '#ded7e8',
        colorBgLayout: '#fbf9fe',
        borderRadius: 10,
        fontFamily: '"PingFang SC", "Microsoft YaHei UI", "Segoe UI", sans-serif',
        controlHeight: 38,
      },
      components: {
        Button: { fontWeight: 600, primaryShadow: 'none' },
        Input: { activeShadow: '0 0 0 3px #5838901a' },
        Card: { borderRadiusLG: 15 },
      },
    }}>
      <App />
    </ConfigProvider>
  </React.StrictMode>,
);
