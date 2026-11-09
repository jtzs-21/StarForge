"""TTFT 分段基线：每题冷热配对串行跑，按 request 关联聚合 p50/p95。"""

import argparse
import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import httpx

QUESTIONS = [
    ("chat", "你好"),
    ("chat", "给我讲个太空笑话"),
    ("chat", "你是谁"),
    ("chat", "早上好"),
    ("chat", "今天心情不错"),
    ("observe", "今晚在杭州能看到木星吗"),
    ("observe", "今晚在广州能看到土星吗"),
    ("observe", "北京今晚能观测猎户座大星云吗"),
    ("observe", "上海今晚能看到火星吗"),
    ("observe", "深圳今晚能看到国际空间站吗"),
    ("data", "今天的NASA每日天文图是什么"),
    ("data", "现在有危险小行星接近地球吗"),
    ("data", "火星的直径是多少"),
    ("research", "木星大红斑为什么是红色的"),
    ("research", "土星环是由什么组成的"),
    ("research", "开普勒-452b的发现有什么意义"),
    ("teach", "用故事给我讲讲潮汐锁定"),
    ("teach", "黑洞信息悖论是怎么回事"),
    ("person", "卡尔·萨根的一生"),
    ("person", "霍金对物理学的贡献"),
]


def pct(vals: list[float], p: float) -> float:
    """线性插值分位数；空样本返回 nan（调用方应先按状态过滤）。"""
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def frame_kind(line: str) -> str | None:
    """这一行是哪种关键帧：`"delta"` / `"error"` / None（其他帧或无法解析）。"""
    if not line.startswith("data: "):
        return None
    try:
        obj = json.loads(line[len("data: "):])
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict):
        return None
    if "delta" in obj:
        return "delta"
    if "error" in obj:
        return "error"
    return None


def sse_flags(lines) -> tuple[bool, bool]:
    """从 SSE 行里判 (有正文 delta, 有错误帧)。纯函数，供离线测试。"""
    has_delta = has_error = False
    for line in lines:
        kind = frame_kind(line)
        if kind == "delta":
            has_delta = True
        elif kind == "error":
            has_error = True
    return has_delta, has_error


def ask(base: str, question: str, thread_id: str, timeout: float = 120.0):
    """发一题。返回 (ttft|None, wall, status)；status ∈ ok/no_delta/error。"""
    t0 = time.monotonic()
    ttft = None
    lines: list[str] = []
    try:
        with httpx.Client(timeout=timeout) as client:
            with client.stream(
                "POST", f"{base}/api/ask/stream",
                json={"request": question, "thread_id": thread_id},
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    lines.append(line)
                    if ttft is None and frame_kind(line) == "delta":
                        ttft = time.monotonic() - t0
    except Exception:
        has_delta, _ = sse_flags(lines)
        return (t0 and None), time.monotonic() - t0, "error"
    wall = time.monotonic() - t0
    has_delta, has_error = sse_flags(lines)
    if has_delta:
        return ttft, wall, "ok"
    return None, wall, "error" if has_error else "no_delta"


_LOG_TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
_RE_SEG = re.compile(r"\[timing\]\[request=[^\]]+\]\[thread=[^\]]+\] (.+?) ([\d.]+)s")
_RE_LLM = re.compile(r"\[timing\]\[request=[^\]]+\]\[thread=[^\]]+\] llm (\S+) ([\d.]+)s")
_RE_TTFT = re.compile(r"\[stream\]\[request=[^\]]+\]\[thread=[^\]]+\] \S*首字 ([\d.]+)s")
_RE_HITS = re.compile(r"L2 命中 (\d+) 条")
_RE_L3 = re.compile(
    r"L3 candidates=(\d+) best=([\d.]+|-) threshold=([\d.]+) hit=(true|false)")


def event_log_path(log_path: Path) -> Path:
    """结构化事件日志与本日志同目录，扩展名固定。"""
    return log_path.with_name("starforge.events.jsonl")


def read_events(path: Path, since_ts: float, until_ts: float) -> list[dict]:
    """读 [since, until] 窗口内的**结构化事件**（epoch 秒）。

    注意文件里**不只有事件**：合并成"一条记录两种渲染"之后，普通文本日志也会
    以 JSON 行的形式落进来（同样带 request_id/thread_id，这是白拿的好处）。
    所以这里按 `event` 字段过滤 —— 否则"本轮有几个事件"这类统计会偏高
    （实测同一次 pytest 里约 17% 的行没有 event）。

    解析失败的行直接跳过。
    """
    if not path.exists():
        return []
    out: list[dict] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        # 现在的文件是合法 JSONL（每行裸 JSON）；这里仍从第一个 `{` 起解析，
        # 只为兼容历史日志里那种带时间戳前缀的旧行（见 scripts/fix_event_log.py）。
        brace = raw.find("{")
        if brace < 0:
            continue
        try:
            obj = json.loads(raw[brace:])
        except (ValueError, TypeError):
            continue
        if not isinstance(obj, dict):
            continue
        # 普通日志行没有 event，不是事件
        if not obj.get("event"):
            continue
        if not isinstance(obj, dict):
            continue
        ts = obj.get("ts")
        # 没有合法 ts 就无法归属到某一轮，直接丢弃（不能被时间窗口"放过"）。
        if not isinstance(ts, (int, float)) or isinstance(ts, bool):
            continue
        if not (since_ts <= ts <= until_ts):
            continue
        out.append(obj)
    return out


def parse_events(events: list[dict], thread_id: str) -> dict:
    """把结构化事件归并成本轮的分段耗时（同段取首次）。"""
    seg: dict[str, list[float]] = {}
    usage: dict[str, int] = {}
    jev: dict | None = None
    safety: dict | None = None
    for ev in events:
        if not isinstance(ev, dict):
            continue
        if (ev.get("thread_id") or "") != thread_id:
            continue
        kind = ev.get("event")
        ms = ev.get("ms")
        # 只接受真实的数字：字符串、布尔、缺失都跳过（否则会污染分位数）。
        if isinstance(ms, bool) or not isinstance(ms, (int, float)):
            ms = None
        if kind == "llm" and ms is not None:
            seg.setdefault(f"llm {ev.get('route', '?')}", []).append(ms / 1000.0)
        elif kind == "stage" and ms is not None:
            seg.setdefault(f"stage {ev.get('stage', '?')}", []).append(ms / 1000.0)
        elif kind == "usage":
            for key in ("input", "output", "cache_read"):
                val = ev.get(key)
                if isinstance(val, int) and not isinstance(val, bool):
                    usage[key] = usage.get(key, 0) + val
        elif kind == "jev":
            jev = {"ok": ev.get("ok"), "choice": ev.get("choice"),
                   "confidence": ev.get("confidence")}
        elif kind == "safety":
            safety = {"verdict": ev.get("verdict")}
    return {"seg": {k: v[:1] for k, v in seg.items()},
            "usage": usage, "jev": jev, "safety": safety}


def read_log_window(path: Path, since: datetime, until: datetime) -> list[str]:
    """读 [since, until] 窗口内的日志行（行首时间戳，秒级）。"""
    if not path.exists():
        return []
    out = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _LOG_TS.match(raw)
        if not m:
            continue
        try:
            ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        if since <= ts <= until:
            out.append(raw)
    return out


def parse_window(lines: list[str], thread_id: str) -> dict:
    """归并**本轮（thread 匹配）**的日志行。"""
    seg: dict[str, list[float]] = {}
    hits: int | None = None
    server_ttft: float | None = None
    l3: dict | None = None
    for line in lines:
        if f"[thread={thread_id}]" not in line:
            continue
        m = _RE_LLM.search(line)
        if m:
            seg.setdefault(f"llm {m.group(1)}", []).append(float(m.group(2)))
            continue
        m = _RE_TTFT.search(line)
        if m:
            server_ttft = float(m.group(1))
            continue
        m = _RE_L3.search(line)
        if m:
            l3 = {"candidates": int(m.group(1)),
                  "best": None if m.group(2) == "-" else float(m.group(2)),
                  "hit": m.group(4) == "true"}
        m = _RE_SEG.search(line)
        if m:
            seg.setdefault(m.group(1), []).append(float(m.group(2)))
        m = _RE_HITS.search(line)
        if m:
            hits = int(m.group(1))
    return {"seg": {k: v[:1] for k, v in seg.items()},
            "l2_hits": hits, "l3": l3, "server_ttft": server_ttft}


def main() -> None:
    ap = argparse.ArgumentParser(description="TTFT 分段基线（冷热配对）")
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--log", default=None, help="服务日志路径（默认 <repo>/data/logs/starforge.log）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 轮（轮 = 题×2，冒烟用）")
    ap.add_argument("--sleep", type=float, default=1.5, help="轮间缓冲秒（日志落盘）")
    args = ap.parse_args()

    log_path = Path(args.log) if args.log else \
        Path(__file__).resolve().parents[3] / "data" / "logs" / "starforge.log"

    plan: list[tuple[str, str, str]] = []
    for hint, q in QUESTIONS:
        plan.append((hint, q, "cold"))
        plan.append((hint, q, "hot"))
    if args.limit:
        plan = plan[: args.limit]

    rows = []
    ev_path = event_log_path(log_path)
    for i, (hint, q, phase) in enumerate(plan):
        tid = f"bench-{i:02d}"
        since = datetime.now().replace(microsecond=0)
        t_since = time.time()
        ttft, wall, status = ask(args.base, q, tid)
        until = (datetime.now() + timedelta(seconds=1)).replace(microsecond=0)
        t_until = time.time() + 2
        time.sleep(args.sleep)
        # 优先读结构化事件（字段名显式，不依赖日志排版）；日志里没有这一段时
        # 再退回文本解析，保证老日志仍可分析。
        ev_win = parse_events(read_events(ev_path, t_since, t_until), tid)
        txt_win = parse_window(read_log_window(log_path, since, until), tid)
        win = {**txt_win}
        win["seg"] = {**txt_win.get("seg", {}), **ev_win.get("seg", {})}
        win["usage"] = ev_win.get("usage", {})
        win["jev"] = ev_win.get("jev")
        win["safety"] = ev_win.get("safety")
        rows.append({"i": i, "hint": hint, "phase": phase, "q": q, "tid": tid,
                     "ttft": ttft, "wall": wall, "status": status, **win})
        ttft_s = f"{ttft:6.2f}s" if ttft is not None else "   --  "
        print(f"[{i:02d}] {phase:4s} {hint:8s} 首字 {ttft_s} · "
              f"整轮 {wall:6.2f}s · {status} · {q[:16]}")

    if not rows:
        print("没有成功的轮次")
        return

    def block(title: str, vals: list[float]) -> None:
        if vals:
            print(f"  {title:34s} n={len(vals):2d}  p50={pct(vals, 50):6.2f}s  "
                  f"p95={pct(vals, 95):6.2f}s  max={max(vals):6.2f}s")

    ok = [r for r in rows if r["status"] == "ok"]
    cold = [r for r in ok if r["phase"] == "cold"]
    hot = [r for r in ok if r["phase"] == "hot"]
    by_q: dict[str, dict[str, dict]] = {}
    for r in ok:
        by_q.setdefault(r["q"], {})[r["phase"]] = r
    pairs = [(v["cold"], v["hot"]) for v in by_q.values()
             if "cold" in v and "hot" in v]
    diffs = [h["ttft"] - c["ttft"] for c, h in pairs]

    print("\n===== 汇总 =====")
    print(f"  轮次：共 {len(rows)} · 有正文 {len(ok)} · "
          f"无正文 {sum(1 for r in rows if r['status'] == 'no_delta')} · "
          f"错误/异常 {sum(1 for r in rows if r['status'] == 'error')}"
          f"（无正文与错误轮不进以下分位数）")
    block("客户端首字 · 全部有正文轮", [r["ttft"] for r in ok])
    block("客户端首字 · 冷轮", [r["ttft"] for r in cold])
    block("客户端首字 · 热轮", [r["ttft"] for r in hot])
    block("配对差值 hot-cold（负=热轮更快）", diffs)
    for label, pred in (
        ("L2 命中的配对", lambda c, h: (h["l2_hits"] or 0) > 0),
        ("L2 未命中的配对", lambda c, h: not (h["l2_hits"] or 0)),
        ("L3 命中的配对", lambda c, h: bool((h["l3"] or {}).get("hit"))),
        ("L3 未命中的配对", lambda c, h: not (h["l3"] or {}).get("hit")),
    ):
        d = [h["ttft"] - c["ttft"] for c, h in pairs if pred(c, h)]
        block(f"其中 {label}", d)
    if diffs:
        neg = sum(1 for d in diffs if d < 0)
        print(f"  配对 {len(diffs)} 对，热轮更快 {neg} 对；"
              f"L2 命中的热轮 {sum(1 for _, h in pairs if (h['l2_hits'] or 0) > 0)} 对"
              f"（chat 题不走检索，热收益来自模型前缀缓存，属预期）")
    hints = sorted({r["hint"] for r in ok})
    for hint in hints:
        block(f"{hint} · 冷", [r["ttft"] for r in cold if r["hint"] == hint])
        block(f"{hint} · 热", [r["ttft"] for r in hot if r["hint"] == hint])

    print("\n-- 服务端分段（按 request 关联，同段取每轮首次）--")
    segs: dict[str, list[float]] = {}
    for r in ok:
        for k, v in r["seg"].items():
            segs.setdefault(k, []).extend(v)
    for k in sorted(segs):
        block(k, segs[k])
    block("服务端首字", [r["server_ttft"] for r in ok if r["server_ttft"] is not None])
    l2 = [r["l2_hits"] for r in ok if r["l2_hits"] is not None]
    if l2:
        print(f"  L2 命中分布（冷轮应全 0）：{sorted(l2)}")

    # 用量与分诊：原来只能靠肉眼看日志，现在按轮汇总。
    with_usage = [r for r in ok if r.get("usage")]
    if with_usage:
        total_in = sum(r["usage"].get("input", 0) for r in with_usage)
        total_out = sum(r["usage"].get("output", 0) for r in with_usage)
        total_hit = sum(r["usage"].get("cache_read", 0) for r in with_usage)
        cache_rate = (total_hit / total_in * 100) if total_in else 0.0
        print(f"\n-- token 用量（{len(with_usage)} 轮有数据）--")
        print(f"  输入 {total_in} tok · 前缀缓存命中 {total_hit}（{cache_rate:.0f}%）"
              f" · 输出 {total_out} tok")

    jev_rows = [r for r in ok if r.get("jev")]
    if jev_rows:
        ok_n = sum(1 for r in jev_rows if r["jev"].get("ok"))
        conf = [r["jev"]["confidence"] for r in jev_rows
                if isinstance(r["jev"].get("confidence"), (int, float))]
        avg = sum(conf) / len(conf) if conf else 0.0
        print(f"\n-- JEV 分诊（{len(jev_rows)} 轮）--")
        print(f"  成功 {ok_n}/{len(jev_rows)} · 平均置信度 {avg:.2f}")

    verdicts: dict[str, int] = {}
    for r in ok:
        v = (r.get("safety") or {}).get("verdict")
        if v:
            verdicts[v] = verdicts.get(v, 0) + 1
    if verdicts:
        print(f"\n-- 安全门 --\n  {verdicts}")


if __name__ == "__main__":
    main()
