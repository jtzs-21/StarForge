"""用量日志要能读到**流式与非流式两种**用量形状（离线，用假消息）。

**这是我自己踩过的 bug**：`usage_log` 一开始只读
`response_metadata["token_usage"]` —— 那是**非流式**（`ainvoke`）才有的字段。
用户实际走的是**流式**（`graph.astream`），流式的用量只在 `usage_metadata` 里。
后果是：本机直调 agent 时日志正常，一上服务器（走 stream_answer）就**永远是空的**，
而"用量可观测"恰恰是为了看真实流量。

用假消息钉住两种形状：少读一种，这个日志就会在真实路径上失效。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starforge.middleware.logger import usage_line, usage_log  # noqa: E402


class _Msg:
    """只保留会读的两个属性。"""

    def __init__(self, usage_metadata=None, response_metadata=None):
        if usage_metadata is not None:
            self.usage_metadata = usage_metadata
        if response_metadata is not None:
            self.response_metadata = response_metadata


def _line(msg):
    return usage_line(msg)


def test_records_from_usage_metadata():
    """流式形状 —— 用户实际走的那条路。"""
    line = _line(_Msg(usage_metadata={
        "input_tokens": 1000, "output_tokens": 50,
        "input_token_details": {"cache_read": 640},
    }))
    assert line and "输入 1000 tok" in line, f"流式形状没被读到: {line}"
    assert "640" in line


def test_records_from_response_metadata():
    """非流式形状 —— ainvoke / 评测路径。"""
    line = _line(_Msg(response_metadata={"token_usage": {
        "prompt_tokens": 900, "completion_tokens": 40,
        "prompt_cache_hit_tokens": 640,
    }}))
    assert line and "输入 900 tok" in line, f"非流式形状没被读到: {line}"
    assert "640" in line


def test_computes_hit_rate():
    line = _line(_Msg(usage_metadata={
        "input_tokens": 1000, "output_tokens": 1,
        "input_token_details": {"cache_read": 710},
    }))
    assert line and "71%" in line, f"命中率没算对: {line}"


def test_silent_when_usage_absent():
    """拿不到用量就返回 None —— 换模型/provider 时不该因为这个日志把请求搞挂。"""
    assert _line(_Msg()) is None
    assert _line(_Msg(usage_metadata={})) is None
    assert _line(_Msg(response_metadata={})) is None


def test_middleware_is_registered_under_its_name():
    """中间件要挂在 `after_model` 上、且用这个名字注册。

    `@after_model` 装饰后拿到的是中间件对象（不可直接调用），所以这里验证的是
    "它确实注册成了 after_model 钩子" —— 名字带 route 的唯一性约定与
    `make_model_log` 一致。
    """
    assert usage_log.name == "usage_log"
    assert callable(usage_log.after_model)
