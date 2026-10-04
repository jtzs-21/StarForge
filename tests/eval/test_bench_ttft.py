"""基线脚本核心逻辑的离线测试。

`bench_ttft` 是关键测量工具：它的分位数、请求归属、首次调用口径一旦悄悄
改变，历史基线就不可再比较 —— 测量工具自己没有测试，等于没有基线。
全部离线（不发请求、不读服务日志文件本体，时间窗用临时文件）。
"""

from datetime import datetime, timedelta
from pathlib import Path

from starforge.eval.bench_ttft import pct, parse_window, read_log_window, sse_flags

# ── 分位数 ──────────────────────────────────────────────────────────────────

def test_pct_empty_is_nan():
    import math
    assert math.isnan(pct([], 50))


def test_pct_single_and_midpoint():
    assert pct([10.0], 50) == 10.0
    assert pct([1.0, 3.0], 50) == 2.0          # 线性插值中点
    assert pct([1.0, 3.0], 100) == 3.0
    assert pct([1.0, 3.0], 0) == 1.0


def test_pct_ignores_order():
    """分位数必须先排序 —— 乱序输入是常态（各轮完成顺序 ≠ 记录顺序）。"""
    assert pct([10.0, 1.0, 5.0], 50) == 5.0


# ── SSE 分类 ────────────────────────────────────────────────────────────────

def test_sse_flags_delta_and_error():
    lines = [
        'data: {"status": "正在分析…"}',
        'data: {"thinking": "嗯"}',             # 思考帧不算正文
        'data: {"delta": "你"}',
        'data: {"delta": "好"}',
    ]
    assert sse_flags(lines) == (True, False)

    assert sse_flags(['data: {"error": "超时"}']) == (False, True)
    assert sse_flags(['data: {"notice": "未取得来源"}']) == (False, False)
    assert sse_flags([]) == (False, False)


def test_sse_flags_parses_json_not_substrings():
    """JSON 顶层键判断，不做子串匹配 —— 文案里含 "delta" 字样的错误帧
    不该被误判成正文（子串写法会在这里悄悄错）。"""
    assert sse_flags(['data: {"error": "invalid delta 字段"}']) == (False, True)
    assert sse_flags([': heartbeat']) == (False, False)      # SSE 注释行
    assert sse_flags(['data: not-json']) == (False, False)


# ── 日志归属与首次调用口径 ──────────────────────────────────────────────────

def test_parse_window_filters_other_requests_and_keeps_only_first_llm_call():
    """按 thread 过滤别人的请求；同名 llm 段只取**第一条**（首字关键路径口径）。
    行格式是**双键**（[request=uuid][thread=...]），单键/旧格式不匹配。"""
    R = "aaaaaaaaaaaaaaaa"          # 服务端 request UUID（bench 拿不到，只看 thread）
    lines = [
        f"2026-10-04 21:00:01 [INFO] [timing][request={R}][thread=bench-01] llm supervisor 2.10s",
        f"2026-10-04 21:00:03 [INFO] [timing][request={R}][thread=bench-01] llm researcher 6.50s",
        # 同轮第二次调用（收尾/工具后）—— 不在首字路径，必须丢弃
        f"2026-10-04 21:00:09 [INFO] [timing][request={R}][thread=bench-01] llm supervisor 1.90s",
        f"2026-10-04 21:00:09 [INFO] [timing][request={R}][thread=bench-01] llm researcher 4.20s",
        # 同秒的其他请求（thread 不同）—— 即使在窗口内也不许进
        "2026-10-04 21:00:03 [INFO] [timing][request=bbbb][thread=other-99] llm supervisor 9.99s",
        "2026-10-04 21:00:03 [INFO] [timing][request=bbbb][thread=other-99] load_memory 8.88s（L1 未中，L2 命中 7 条）",
        # 无关联/单键的旧格式行 —— 归属不完整，宁缺勿混
        f"2026-10-04 21:00:02 [INFO] [timing][request={R}] load_memory 5.55s（L1 未中，L2 命中 3 条）",
        "2026-10-04 21:00:02 [INFO] [timing] load_memory 4.44s（L1 未中，L2 命中 3 条）",
        # 本轮自己的段
        f"2026-10-04 21:00:03 [INFO] [timing][request={R}][thread=bench-01] load_memory 2.69s（L1 未中，L2 命中 1 条）",
        f"2026-10-04 21:00:03 [INFO] [timing][request={R}][thread=bench-01] L3 candidates=2 best=0.63 threshold=0.70 hit=false",
        f"2026-10-04 21:00:04 [INFO] [timing][request={R}][thread=bench-01] 安全门×记忆 并行墙钟 2.70s",
        f"2026-10-04 21:00:10 [INFO] [stream][request={R}][thread=bench-01] 服务端首字 8.10s（请求：你好）",
    ]
    win = parse_window(lines, "bench-01")

    assert win["seg"]["llm supervisor"] == [2.10], "第二次调用没被丢掉"
    assert win["seg"]["llm researcher"] == [6.50], "第二次调用没被丢掉"
    assert win["seg"]["load_memory"] == [2.69], "其他请求/单键/旧格式行污染了统计"
    assert win["seg"]["安全门×记忆 并行墙钟"] == [2.70]
    assert win["l2_hits"] == 1, "L2 命中应取本轮而非 other-99 的 7"
    assert win["server_ttft"] == 8.10
    # L3 遥测：未过阈也要拿到 best（0.63 < 0.70 → hit=false 可区分"差一点"）
    assert win["l3"] == {"candidates": 2, "best": 0.63, "hit": False}, win["l3"]


def test_parse_window_no_rows_is_safe():
    win = parse_window([], "bench-00")
    assert win["seg"] == {}
    assert win["l2_hits"] is None
    assert win["l3"] is None
    assert win["server_ttft"] is None


# ── 时间窗读取 ──────────────────────────────────────────────────────────────

def test_read_log_window_bounds_are_inclusive(tmp_path: Path):
    log = tmp_path / "s.log"
    log.write_text(
        "2026-10-04 21:00:00 [INFO] a\n"
        "2026-10-04 21:00:05 [INFO] b\n"
        "2026-10-04 21:00:10 [INFO] c\n",
        encoding="utf-8",
    )
    base = datetime(2026, 10, 4, 21, 0, 3)
    lines = read_log_window(log, base, base + timedelta(seconds=6))
    assert len(lines) == 1 and "b" in lines[0]      # 只有 21:00:05 在 [3s, 9s] 内

    lines = read_log_window(log, base, base + timedelta(seconds=10))
    assert len(lines) == 2                            # 边界含端点

    assert read_log_window(tmp_path / "missing.log", base, base) == []


def test_frame_kind_is_the_single_frame_judgment():
    """TTFT 记录与状态分类必须共用同一个判据 —— 两套判据（JSON vs 子串）
    迟早漂移，子串那套已被 `{"error": "invalid delta 字段"}` 证伪。"""
    from starforge.eval.bench_ttft import frame_kind

    assert frame_kind('data: {"delta": "你"}') == "delta"
    assert frame_kind('data: {"error": "invalid delta 字段"}') == "error"
    assert frame_kind('data: {"thinking": "嗯"}') is None
    assert frame_kind(': heartbeat') is None          # SSE 注释行
    assert frame_kind('data: not-json') is None
    assert frame_kind("") is None
