"""用量日志要能读到**流式与非流式两种**用量形状（离线，用假消息）。"""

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
    """消毒客户端可控的 thread_id（防换行/`]` 伪造日志行）。"""
    from starforge.middleware.logger import display_thread, safe_thread
    from starforge.middleware.logger import event_thread

    evil = "abc]\n2026-10-05 00:00:00 [INFO] 伪造行"
    out = safe_thread(evil)
    assert "\n" not in out and "]" not in out, out
    assert safe_thread("bench-07") == "bench-07"      # bench 的字符集不受影响

    # 空值是**空**，不是哨兵：结构化事件里 `"-"` 会被当成真实会话，
    # 还会让 _ContextFilter 误以为"已有归属"而不补上下文。
    assert safe_thread("") == ""
    assert event_thread("") == ""
    # 只有给人看的文本渲染才用 `-` 占位
    assert display_thread("") == "-"
    assert display_thread("bench-07") == "bench-07"


def test_timing_prefix_has_both_keys_and_skips_empty():
    from starforge.middleware.logger import timing_prefix

    both = timing_prefix("uuid-1", "bench-07")
    assert both == "[timing][request=uuid-1][thread=bench-07]", both
    # 两键都缺：退回裸前缀（外部直调不许让打点失效，只是按键过滤的消费方跳过）
    assert timing_prefix("", "") == "[timing]"
    # thread 即使被消毒也始终在场（bench 靠它过滤）
    assert "[thread=bench-07]" in timing_prefix("uuid-1", "bench-07")
