"""压测专用 server 启动入口:先注入假模型,再启动 FastAPI。

用法(在项目根):
    uv run python perf/server_entry.py
启动后监听 127.0.0.1:8000,与 settings.allowed_origins 匹配,locust 才能通过来源校验。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from perf.fake_model import install_fake_model  # noqa: E402

_replaced = install_fake_model()
print("[perf] 假模型已注入,直接绑定替换模块:", _replaced)

import uvicorn  # noqa: E402

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, log_level="warning")
