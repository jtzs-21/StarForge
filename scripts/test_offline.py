"""在临时目录中运行隔离网络与用户数据的 pytest。"""

import logging
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    paths = [str(root / p) for p in sys.argv[1:] if not p.startswith("-")]
    flags = [p for p in sys.argv[1:] if p.startswith("-")]
    os.environ.update({
        "PYTHON_DOTENV_DISABLED": "1", "LANGSMITH_TRACING": "false",
        "LANGCHAIN_TRACING_V2": "false", "MEM0_TELEMETRY": "false",
        "DEEPSEEK_API_KEY": "offline-test", "DEEPSEEK_BASE_URL": "https://invalid.example/v1",
        "EMBEDDING_API_KEY": "offline-test", "EMBEDDING_BASE_URL": "https://invalid.example/v1",
        "EMBEDDING_MODEL": "offline-test", "FIRECRAWL_API_KEY": "", "TAVILY_API_KEY": "",
        "BOCHA_API_KEY": "", "API_TOKEN": "", "JEV_API_URL": "", "JEV_API_KEY": "",
        "REDIS_URL": "redis://127.0.0.1:1", "MILVUS_URI": "http://127.0.0.1:1",
        "APIHZ_ID": "", "APIHZ_KEY": "", "NASA_API_KEY": "",
    })
    sys.dont_write_bytecode = True
    logging.getLogger("starforge").addHandler(logging.NullHandler())
    local = threading.local()
    original_pair = socket.socketpair

    def internal_pair(*args, **kwargs):
        local.internal_pair = True
        try:
            return original_pair(*args, **kwargs)
        finally:
            local.internal_pair = False

    def no_network(event, args):
        if event in ("socket.connect", "socket.getaddrinfo") and not getattr(local, "internal_pair", False):
            raise RuntimeError("Offline test: network disabled")

    socket.socketpair = internal_pair
    sys.addaudithook(no_network)
    sys.path.insert(0, str(root / "src"))
    previous = Path.cwd()
    temp_root = root / ".pytest-tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="starforge-tests-", dir=temp_root) as tmp:
        if not any(arg.startswith("--basetemp") for arg in flags):
            flags.append("--basetemp=" + str(Path(tmp) / "pytest"))
        os.chdir(tmp)
        try:
            import starforge.sources.memory as memory
            memory.DB_PATH = Path(tmp) / "memory.db"
            import pytest
            return pytest.main([*(paths or [str(root / "tests")]),
                                *flags, "-p", "no:cacheprovider", "--tb=short"])
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    raise SystemExit(main())
