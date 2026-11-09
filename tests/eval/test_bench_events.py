"""bench 读结构化事件的解析（离线，纯函数）。"""

import json
import time
from pathlib import Path

from starforge.eval.bench_ttft import event_log_path, parse_events, read_events


def _write_events(path: Path, rows: list[dict]) -> None:
    """按真实日志格式写：logging 前缀 + JSON。"""
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(f"2026-11-09 10:00:00 [INFO] {json.dumps(row, ensure_ascii=False)}\n")


def test_parse_events_flattens_routes_and_stages():
    """llm/stage 都变成 `分段名 -> [秒]`，与旧文本解析的键不同但语义一致。"""
    now = time.time()
    events = [
        {"ts": now, "event": "llm", "route": "researcher", "ms": 3200.0,
         "thread_id": "bench-00"},
        {"ts": now, "event": "stage", "stage": "safety_gate", "ms": 800.0,
         "thread_id": "bench-00"},
    ]
    out = parse_events(events, "bench-00")

    assert out["seg"]["llm researcher"] == [3.2]
    assert out["seg"]["stage safety_gate"] == [0.8]


def test_parse_events_sums_usage():
    now = time.time()
    events = [
        {"ts": now, "event": "usage", "input": 100, "output": 20,
         "cache_read": 80, "thread_id": "t1"},
        {"ts": now, "event": "usage", "input": 50, "output": 10,
         "cache_read": 40, "thread_id": "t1"},
    ]
    out = parse_events(events, "t1")
    assert out["usage"] == {"input": 150, "output": 30, "cache_read": 120}


def test_parse_events_filters_by_thread():
    now = time.time()
    events = [
        {"ts": now, "event": "llm", "route": "a", "ms": 100.0, "thread_id": "t1"},
        {"ts": now, "event": "llm", "route": "b", "ms": 200.0, "thread_id": "t2"},
    ]
    out = parse_events(events, "t1")
    assert list(out["seg"]) == ["llm a"]


def test_parse_events_keeps_jev_and_safety():
    now = time.time()
    events = [
        {"ts": now, "event": "jev", "ok": True, "choice": "research",
         "confidence": 0.92, "thread_id": "t1"},
        {"ts": now, "event": "safety", "verdict": "safe", "thread_id": "t1"},
    ]
    out = parse_events(events, "t1")
    assert out["jev"]["choice"] == "research"
    assert out["jev"]["confidence"] == 0.92
    assert out["safety"]["verdict"] == "safe"


def test_parse_events_survives_garbage():
    """脏数据不能让统计崩，也不能污染分位数。

    `parse_events` 只管归并；时间窗归属由 `read_events` 负责（见下一个用例）。
    """
    now = time.time()
    events = [
        {"ts": now, "event": "llm", "route": "a", "ms": "not-a-number",
         "thread_id": "t1"},
        {"ts": now, "event": "llm", "thread_id": "t1"},          # 缺 ms
        {"ts": now, "event": "llm", "route": "c", "ms": True,
         "thread_id": "t1"},                                     # 布尔不是耗时
        {"ts": now, "event": "llm", "route": "d", "ms": 250.0,
         "thread_id": "t1"},                                     # 唯一合法的
    ]
    out = parse_events(events, "t1")
    assert out["seg"] == {"llm d": [0.25]}, out


def test_read_events_drops_events_without_a_timestamp(tmp_path):
    """没有 ts 的事件无法归属到某一轮，读取阶段就该丢掉。"""
    log = tmp_path / "events.jsonl"
    base = time.time()
    _write_events(log, [
        {"ts": base, "event": "in"},
        {"event": "no-ts"},          # 缺时间戳
    ])
    out = read_events(log, base - 1, base + 1)
    assert [e["event"] for e in out] == ["in"]


def test_read_events_respects_the_window_and_skips_bad_lines(tmp_path):
    log = tmp_path / "events.jsonl"
    base = time.time()
    _write_events(log, [
        {"ts": base - 100, "event": "old"},
        {"ts": base, "event": "in"},
        {"ts": base + 100, "event": "late"},
    ])
    with log.open("a", encoding="utf-8") as f:
        f.write("这不是 JSON\n")

    out = read_events(log, base - 1, base + 1)
    assert [e["event"] for e in out] == ["in"]


def test_read_events_skips_plain_log_lines(tmp_path):
    """合并成一条记录两种渲染后，文件里也有普通日志行 —— 它们不是事件。

    实测同一次 pytest 里约 17% 的行没有 `event`；不过滤的话"本轮几个事件"
    这类统计会整体偏高。
    """
    log = tmp_path / "e.jsonl"
    base = time.time()
    _write_events(log, [
        {"ts": base, "event": "llm", "ms": 100},
        {"ts": base, "level": "INFO", "message": "普通文本日志"},
        {"ts": base, "level": "INFO", "message": "另一条普通日志"},
        {"ts": base, "event": "usage", "input": 10},
    ])

    out = read_events(log, base - 1, base + 1)
    assert [e["event"] for e in out] == ["llm", "usage"]


def test_read_events_on_missing_file_is_empty(tmp_path):
    assert read_events(tmp_path / "nope.jsonl", 0, time.time()) == []


def test_event_log_sits_next_to_the_text_log():
    p = Path("/tmp/logs/starforge.log")
    assert event_log_path(p).name == "starforge.events.jsonl"
