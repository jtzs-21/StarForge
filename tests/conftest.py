"""pytest 全局配置：把 src/ 放进 import 路径。"""
import os
import sys
from pathlib import Path

import pytest

# 测试**永不上传**追踪数据，且这里必须早于任何 `starforge` 的 import。
#
# 两个理由，缺哪个都该关：跑测试不该依赖外部服务（没网就慢、挂了就红），以及它会
# **烧配额** —— LangSmith 免费版每月 5000 条 trace，而这里 9 个测试文件会真的跑图，
# 一天跑几遍就吃掉可观的一块。2026-09-20 本月的额度就是用尽在这里和日常调试上。
#
# 放在 conftest 而不是只改 .env：`.env` 是给**应用**用的，某人为了排查问题把它打开，
# 不应该连带让整个测试套件开始往外传数据。要追踪某个测试时，在命令行显式覆盖即可。
for _var in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
    os.environ[_var] = "false"

# 日志必须写进**测试自己的临时目录**：logger 在 import 期就挂 handler，
# 不隔离的话每跑一次测试就往 `data/logs/` 里灌几百条事件（实测四轮 pytest
# 留下了 2196 条），生产日志被测试噪音淹没。
os.environ["STARFORGE_LOG_DIR"] = str(
    Path(__file__).resolve().parent / ".test-logs"
)

# JEV 分诊同理：清空地址与密钥 → `classify` 恒返回 None → 全链路测试走总指挥原路径。
# 测试进程会 `load_dotenv` 读到真配置（且 load_dotenv 默认不覆盖**已存在**的环境
# 变量，所以这里必须在 starforge 被 import 之前设），不清的话每个走安全门的
# e2e 都会真发 HTTP —— 慢、依赖外网、烧配额，还会让顶替首调打乱假模型的脚本时序。
# 单测要验证 JEV 行为时在自己文件里 monkeypatch 覆盖（见 test_jev_router）。
os.environ["JEV_API_URL"] = ""
os.environ["JEV_API_KEY"] = ""
os.environ["JEV_MODEL"] = ""
os.environ["JEV_TIMEOUT"] = ""
# 快路径开关钉在 on：否则 .env 里日后写的 off/shadow 会静默改变全链路测试
# 走的路径（要测 shadow/off 的用例在自己文件里 monkeypatch 覆盖）。
os.environ["JEV_FASTPATH_MODE"] = "on"
# 分诊缓存默认关掉：同一个问题在多个用例里被反复 classifiy，开着会让"这次发了
# 几次请求"这类断言互相污染。要测缓存本身的用例自己设 TTL（见 test_jev_router）。
os.environ["JEV_CACHE_TTL"] = "0"

# 记忆重排（百炼 qwen3-vl-rerank）在生产里是**常开**的，但测试不该真调外部接口 ——
# 慢、依赖外网、烧配额。这里把重排客户端打断，走"失败→退回 RRF 序"的分支，
# 顺便让所有单测都覆盖到这条降级路径。要测重排本身的用例在自己文件里覆盖这个 patch
# （见 tests/memory/test_retrieval.py）。


@pytest.fixture(autouse=True)
def _no_rerank_call(monkeypatch):
    import starforge.sources.retrieval as _retrieval

    class _Boom:
        def post(self, *_a, **_kw):
            raise RuntimeError("测试不调重排接口")

    monkeypatch.setattr(_retrieval, "_client", lambda: _Boom())

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
