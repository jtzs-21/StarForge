"""JEV 路由评测脚本的离线测试。

同 `test_bench_ttft` 的理由：这把尺子要输出「准确率 / 延迟 / confidence 分布」
三个数来决定要不要换路由器 —— 判据构造或汇总口径悄悄变了，结论就不可信。
全部离线（不发网络请求）。
"""

import math

from starforge.eval.dataset import ROUTE_LABELS
from starforge.eval.jev_route_check import (
    build_compound_payload,
    build_criteria,
    build_payload,
    compound_label,
    margin_of,
    scan_compound_thresholds,
    scan_route_thresholds,
    summarize,
)


# ── 判据构造 ────────────────────────────────────────────────────────────────

def test_build_criteria_covers_all_route_labels():
    """criteria 的 key 必须恰好是 7 个路由标签 —— 少一个选项，那类题就没得选，
    准确率会被系统性拉低还看不出原因（key 用 worker 名是最容易犯的错）。"""
    criteria = build_criteria()
    assert set(criteria) == set(ROUTE_LABELS)
    assert len(criteria) == 7
    assert all(desc.strip() for desc in criteria.values())


def test_build_payload_shape():
    payload = build_payload("今晚能看到土星吗", "jev-latest", build_criteria())
    assert payload["state"] == "今晚能看到土星吗"
    assert payload["model"] == "jev-latest"
    route = payload["questions"]["route"]
    assert route["type"] == "choice"
    assert route["instructions"]
    assert set(route["criteria"]) == set(ROUTE_LABELS)


def test_build_compound_payload_is_noul():
    payload = build_compound_payload("先查A，再帮我观测B", "jev-latest")
    q = payload["questions"]["is_compound"]
    assert q["type"] == "noul"
    assert q["instructions"]   # 空指令 = 白跑一轮还看不出原因


def test_compound_label_boundary():
    """0.5 归 single —— 与 declared_parts 默认 1 同向：拿不准就当单部分走原路。"""
    assert compound_label(0.5) == "single"
    assert compound_label(0.49) == "single"
    assert compound_label(0.51) == "multi"


# ── 汇总口径 ────────────────────────────────────────────────────────────────

def _row(**kw) -> dict:
    base = {"id": "t", "expected": "research", "choice": "research",
            "confidence": 0.9, "ms": 100.0, "ok": True, "failed": False}
    base.update(kw)
    return base


def test_summarize_splits_failed_from_wrong():
    """请求失败与判错必须分开计 —— 混在一起会让「网络挂了」看起来像「模型不行」。"""
    rows = [
        _row(),
        _row(id="w", choice="teach", ok=False),                       # 判错
        _row(id="f", failed=True, ok=False, choice=""),               # 请求失败
    ]
    s = summarize(rows)
    assert (s["n"], s["done"], s["failed"]) == (3, 2, 1)
    assert (s["correct"], s["acc"]) == (1, 0.5)
    assert s["confusion"] == {("research", "teach"): 1}


def test_summarize_low_conf_and_latency():
    rows = [
        _row(id="a", confidence=0.4, ms=100.0),
        _row(id="b", confidence=0.6, ms=300.0),
        _row(id="f", failed=True, ms=0.0),  # 失败行不进延迟与低置信统计
    ]
    s = summarize(rows)
    assert [r["id"] for r in s["low_conf"]] == ["a"]
    assert s["ms_p50"] == 200.0   # [100, 300] 线性插值中点
    assert s["ms_p95"] == 290.0   # 100 + 200×0.95


def test_summarize_empty_is_nan_not_crash():
    s = summarize([])
    assert math.isnan(s["acc"])
    assert math.isnan(s["ms_p50"])


# ── 阈值曲线（评审第 1 条：宁可降覆盖率也别让错题进快路径） ────────────────

def test_margin_of_top1_minus_top2():
    assert abs(margin_of({"a": 0.52, "b": 0.48, "c": 0.0}) - 0.04) < 1e-9
    assert abs(margin_of({"a": 0.9, "b": 0.1}) - 0.8) < 1e-9
    assert margin_of({"a": 1.0}) == 0.0     # 单选项没有 margin
    assert margin_of({}) == 0.0


def test_scan_route_thresholds_counts_wrong_in_fastpath():
    """θ 提高 → 覆盖降、错入必须单调不增 —— 这张表是定生产阈值的依据。"""
    rows = [
        _row(id="a", confidence=0.99, ok=True),
        _row(id="b", confidence=0.93, ok=True),
        _row(id="c", confidence=0.60, ok=False),   # 中档错题：逼出「错入」列
        _row(id="d", confidence=0.44, ok=False),
    ]
    table = {r["theta"]: r for r in scan_route_thresholds(rows)}
    # θ=0.55：0.99/0.93/0.60 进 → 错入 1；θ≥0.70 拦下 0.60 → 错入归零
    assert table[0.55]["covered"] == 3 and table[0.55]["wrong"] == 1
    assert table[0.70]["covered"] == 2 and table[0.70]["wrong"] == 0
    assert table[0.85]["covered"] == 2 and table[0.85]["wrong"] == 0
    assert table[0.95]["covered"] == 1 and table[0.95]["wrong"] == 0
    # 高阈值的直答准确率必须是 100%（低阈值可以不是）
    assert table[0.85]["acc"] == 1.0


def test_scan_compound_thresholds_separates_leak_from_block():
    rows = [
        _row(id="m1", expected="multi", noul=0.13, ok=False),
        _row(id="m2", expected="multi", noul=0.35, ok=False),
        _row(id="m3", expected="multi", noul=0.80, ok=True),
        _row(id="s1", expected="single", noul=0.10, ok=True),
        _row(id="s2", expected="single", noul=0.60, ok=False),
    ]
    table = {r["theta"]: r for r in scan_compound_thresholds(rows)}
    # θ=0.2：noul 0.13 的复合题漏过去（残留），0.35 被拦
    assert table[0.2]["multi_leaked"] == 1 and table[0.2]["multi_total"] == 3
    # θ=0.5：0.13 与 0.35 都漏；单意图里 0.60 被拦（只丢加速）
    assert table[0.5]["multi_leaked"] == 2
    assert table[0.5]["single_blocked"] == 1 and table[0.5]["single_total"] == 2
