"""pytest 全局配置：把 src/ 放进 import 路径。"""
import os
import sys
from pathlib import Path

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

# JEV 分诊同理：清空 key → `classify` 恒返回 None → 全链路测试走总指挥原路径。
# 测试进程会 `load_dotenv` 读到真 key（且 load_dotenv 默认不覆盖**已存在**的环境
# 变量，所以这里必须在 starforge 被 import 之前设），不清的话每个走安全门的
# e2e 都会真发 HTTP —— 慢、依赖外网、烧配额，还会让顶替首调打乱假模型的脚本时序。
# 单测要验证 JEV 行为时在自己文件里 monkeypatch 覆盖（见 test_jev_fastpath）。
os.environ["TYPESAFE_API_KEY"] = ""
# JEV_API_KEY 是更优先的密钥变量名，漏清就等于没清 —— 有 key 时 `"typesafe" in api_url`
# 那道弃权判断不生效，测试会真的打到默认端点（451，超时才失败）。两处都得清。
os.environ["JEV_API_KEY"] = ""
# 端点也钉回 typesafe：.env 里若配了兼容端点（免 key 的 Simple Jev），清 key 就挡不住了。
os.environ["JEV_API_URL"] = ""
os.environ["JEV_MODEL"] = ""
os.environ["JEV_TIMEOUT"] = ""
# 快路径开关钉在 on：否则 .env 里日后写的 off/shadow 会静默改变全链路测试
# 走的路径（要测 shadow/off 的用例在自己文件里 monkeypatch 覆盖）。
os.environ["JEV_FASTPATH_MODE"] = "on"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
