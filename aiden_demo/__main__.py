"""提供逐行交互和标准输入模式，实时呈现安全的客服处理步骤。"""

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from .orders import OrderTools
from .session import SupportSession
from .settings import Settings


class Progress:
    """只记录程序给出的安全阶段，异常时也不输出底层响应。"""

    def __init__(self) -> None:
        """设置启动阶段，供初始化失败时显示。"""
        self.stage = "运行配置"

    def emit(self, message: str) -> None:
        """立即打印安全阶段 message，并保存纯阶段前缀以供错误提示。"""
        self.stage = message.split("：", 1)[0]
        print(f"[进度] {message}", file=sys.stderr, flush=True)


def main() -> int:
    """启动固定顾客会话；在进程边界安全报告错误并终止。"""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="只读客服 CLI。直接输入自然语言问题，输入 /exit 或发出 EOF 后退出。")
    parser.parse_args()
    # 禁用第三方日志，所有可见进度都使用本程序固定字段。
    logging.disable(logging.CRITICAL)
    progress = Progress()
    try:
        load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False, encoding="utf-8-sig")
        settings = Settings()
        session = SupportSession(
            settings.chat(), OrderTools(settings.database_url, settings.customer_id),
            lambda: settings.knowledge(progress.emit), progress.emit,
        )
        progress.emit("会话：只读顾客范围已固定")
        interactive = sys.stdin.isatty()
        if interactive:
            print("请输入客服问题（请勿输入密码、电话或地址）；/exit 结束。", flush=True)
        while True:
            if interactive:
                print("你：", end="", flush=True)
            line = sys.stdin.readline()
            if not line or line.strip() in {"/exit", "/退出"}:
                return 0
            text = line.strip()
            if not text:
                continue
            if len(text) > 1500:
                print("客服：问题超过 1500 字，请分开提问。", flush=True)
                continue
            print(f"客服：{session.reply(text)}", flush=True)
    except KeyboardInterrupt:
        print("\n会话已结束。", file=sys.stderr, flush=True)
        return 130
    except Exception as error:
        print(f"处理失败（{progress.stage}，{type(error).__name__}），会话已结束。", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
