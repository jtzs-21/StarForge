"""TTFT 分段基线：每题冷热配对串行跑，按 request 关联聚合 p50/p95。

**为什么需要它**：单题真跑只能证明"两路重叠了"，证明不了稳定线上收益
（样本小、无分位数、不分冷热）。第一版基线被评审指出三处口径问题，
本版逐条修正：

1. **冷热配对**（P1-1）：热轮复用前 5 题（全是 chat）与混合路由的冷轮比，
   差值里混着"chat 本来就快"——现在每题紧跟自己的热轮，输出**逐对差值**，
   并按路由与实际 L2 命中分组；
2. **请求级关联**（P1-2）：时间戳只有秒级，窗口法会把同秒的其他请求算进
   本轮（实测 n>25）——服务端 `[timing][request=xxx]` 带 thread_id，
   本脚本按 `bench-xx` 精确过滤，别人的请求一条都进不来；
3. **首次调用口径**（P1-3）：只有每条路径的**第一次**模型调用在首字关键
   路径上（supervisor 收尾、工具后的第二轮生成都在首字之后）——
   同名段只取窗口内第一条；
4. **无 delta 不冒充 TTFT**（P1-4）：超时/错误/无正文的轮返回 None 状态，
   不进分位数，单独计数 —— 否则整轮墙钟会伪装成"首字"污染 p50/p95。

用法（先起服务，日志写 data/logs/starforge.log）：

    python -m starforge.eval.bench_ttft                # 20 题 × 冷热 = 40 轮
    python -m starforge.eval.bench_ttft --limit 4      # 快速冒烟（2 对）
"""

import argparse
import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import httpx

# 题库：覆盖六路由的 20 题；每题跑两遍（cold → 紧跟 hot，间隔越短越可能命中
# L2 的 60s TTL）。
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
    """这一行是哪种关键帧：`"delta"` / `"error"` / None（其他帧或无法解析）。

    **唯一的判帧入口** —— TTFT 记录与最终状态分类都走这里。两套判据
    （一处 JSON、一处子串）迟早漂移：子串那次会被
    `{"error": "invalid delta 字段"}` 这类文案误判成正文。
    JSON 顶层键判断，注释行/非 JSON 安静跳过；测量工具不该依赖序列化形状。
    """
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
                    # 与最终状态分类同一个判据（frame_kind），两套判据会漂移
                    if ttft is None and frame_kind(line) == "delta":
                        ttft = time.monotonic() - t0
    except Exception:
        has_delta, _ = sse_flags(lines)
        return (t0 and None), time.monotonic() - t0, "error"
    wall = time.monotonic() - t0
    has_delta, has_error = sse_flags(lines)
    if has_delta:
        return ttft, wall, "ok"
    # 无正文：**不把墙钟冒充成 TTFT** —— 那会把最慢的轮伪装成"首字很慢"
    # 还是"首字很快"的反向污染（错误轮往往更快结束），两种都毁分位数。
    return None, wall, "error" if has_error else "no_delta"


_LOG_TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
# 要求**双键完整**（[request=uuid][thread=safe]）：单键/旧格式行不匹配 ——
# 归属不完整就不进统计（宁缺勿混）。过滤按 [thread=...] 做（bench 控制
# thread 唯一且字符集安全；request 是服务端 UUID，客户端拿不到）。
_RE_SEG = re.compile(r"\[timing\]\[request=[^\]]+\]\[thread=[^\]]+\] (.+?) ([\d.]+)s")
_RE_LLM = re.compile(r"\[timing\]\[request=[^\]]+\]\[thread=[^\]]+\] llm (\S+) ([\d.]+)s")
_RE_TTFT = re.compile(r"\[stream\]\[request=[^\]]+\]\[thread=[^\]]+\] \S*首字 ([\d.]+)s")
_RE_HITS = re.compile(r"L2 命中 (\d+) 条")
_RE_L3 = re.compile(
    r"L3 candidates=(\d+) best=([\d.]+|-) threshold=([\d.]+) hit=(true|false)")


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
    """归并**本轮（thread 匹配）**的日志行。

    - 只收 `[thread={thread_id}]` 的行：同秒/窗口内的其他请求被彻底排除
      （request 是服务端 UUID 客户端拿不到，bench 自己控制 thread 唯一）；
    - 每条路径的 llm 调用**只取第一条**（文件顺序 = 时间序）—— 首字关键路径
      只含首次调用，收尾与工具后的第二轮生成不进来；
    - 其余段（load_memory / L3 / safety_gate / 墙钟 / summarize）每轮至多一条，照收。
    """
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
    # 首次调用口径：同名段多条时只留第一条（其余在首字之后）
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

    # 每题两轮紧跟：cold 立刻 hot —— 间隔越短，L2（TTL 60s）与模型前缀缓存
    # 越可能还在；冷轮自己跑得久的题（研究/科普）热轮可能失配，**按实测
    # l2_hits 标注**，不假设命中。
    plan: list[tuple[str, str, str]] = []
    for hint, q in QUESTIONS:
        plan.append((hint, q, "cold"))
        plan.append((hint, q, "hot"))
    if args.limit:
        plan = plan[: args.limit]

    rows = []
    for i, (hint, q, phase) in enumerate(plan):
        tid = f"bench-{i:02d}"
        # 时间边界对齐到**整秒**：日志时间戳只有秒级，带微秒的 since 会把
        # "同秒内更早时刻"的日志排除掉 —— 快路径（热轮 L1 命中）常在开始的
        # 同一秒内完成，第二版基线缺的 6 条 load_memory 就疑似这个边界。
        # 归属靠 [thread=...] 精确过滤，窗口放宽 ±1s 无副作用。
        since = datetime.now().replace(microsecond=0)
        ttft, wall, status = ask(args.base, q, tid)
        until = (datetime.now() + timedelta(seconds=1)).replace(microsecond=0)
        time.sleep(args.sleep)  # 尾部日志（评审/记忆）落盘进窗口
        win = parse_window(read_log_window(log_path, since, until), tid)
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
    # 配对：同题 cold/hot 都 ok 才成对，输出差值（hot - cold，负数=热轮更快）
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
    # 按**实测命中态**分列：命中才可能有缓存收益，混在一起看不出机制
    # （且 L2 命中对数通常个位数，混进全量会被淹没）。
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
    # 分路由的冷/热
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


if __name__ == "__main__":
    main()
