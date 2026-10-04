"""用量日志要能读到**流式与非流式两种**用量形状（离线，用假消息）。

`usage_log` 一开始只读 `response_metadata["token_usage"]` —— 那是**非流式**
（`ainvoke`）才有的字段。用户实际走的是**流式**（`graph.astream`），流式的用量只在
`usage_metadata` 里。后果是：本机直调 agent 时日志正常，一上服务器（走 stream_answer）
就**永远是空的**，而"用量可观测"恰恰是为了看真实流量。

用假消息钉住两种形状：少读一种，这个日志就会在真实路径上失效。
"""

from starforge.middleware.logger import usage_line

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


# ── 请求归属：双键与消毒（第三轮评审 P1：thread_id 客户端可控） ─────────────

def test_safe_thread_strips_log_injection():
    """thread_id 是客户端可控的 —— 换行/`]` 必须消毒，否则能伪造日志行、
    破坏 `[thread=...]` 解析。"""
    from starforge.middleware.logger import safe_thread

    evil = "abc]\n2026-10-05 00:00:00 [INFO] 伪造行"
    out = safe_thread(evil)
    assert "\n" not in out and "]" not in out, out
    assert safe_thread("bench-07") == "bench-07"      # bench 的字符集不受影响
    assert safe_thread("") == "-"                      # 空也有确定输出


def test_timing_prefix_has_both_keys_and_skips_empty():
    from starforge.middleware.logger import timing_prefix

    both = timing_prefix("uuid-1", "bench-07")
    assert both == "[timing][request=uuid-1][thread=bench-07]", both
    # 两键都缺：退回裸前缀（外部直调不许让打点失效，只是按键过滤的消费方跳过）
    assert timing_prefix("", "") == "[timing]"
    # thread 即使被消毒也始终在场（bench 靠它过滤）
    assert "[thread=bench-07]" in timing_prefix("uuid-1", "bench-07")
