"""TTFT 分段基线：串行发 N 题，聚合客户端首字与服务端 [timing] 分段，输出 p50/p95。

**为什么需要它**：单题真跑只能证明"两路重叠了"，证明不了稳定线上收益
（样本小、无分位数、不分冷热）。评审明确要求 10~30 轮固定基线 —— 每次动
关键路径（并行、路由、快速路径）前后各跑一遍，才有可对比的数。

用法（先起服务，日志写 data/logs/starforge.log）：

    python -m starforge.eval.bench_ttft                # 全量 25 轮（20 冷 + 5 热）
    python -m starforge.eval.bench_ttft --limit 5      # 快速冒烟

数据来源两条：
- 客户端：SSE 首个 delta 的墙钟（用户口径，含网络）与整轮墙钟；
- 服务端：按请求时间窗从 starforge.log 抓 [timing] / [stream] 行
  （summarize / load_memory / safety_gate / 并行墙钟 / llm <route> / refuse /
   服务端首字）——串行发题 + 题间 1.5s 缓冲，时间窗隔离足够。
"""

import argparse
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

import httpx

# 题库：覆盖六条路由；前 20 为冷（每题不同），后 5 复用前面的题 = 热
# （L2 Milvus 结果缓存 TTL 60s，紧接着重跑命中即热）。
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
HOT_REPLAY = 5  # 复用前 N 题作为热轮


def pct(vals: list[float], p: float) -> float:
    """线性插值分位数（样本量小，不用 statistics.quantiles 的严格边界）。"""
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def ask(base: str, question: str, thread_id: str, timeout: float = 120.0) -> tuple[float, float]:
    """发一题：返回 (客户端 TTFT, 整轮墙钟) 秒。取首个 delta 为首字。"""
    t0 = time.monotonic()
    ttft = None
    with httpx.Client(timeout=timeout) as client:
        with client.stream(
            "POST", f"{base}/api/ask/stream",
            json={"request": question, "thread_id": thread_id},
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line.startswith("data: ") and '"delta"' in line and ttft is None:
                    ttft = time.monotonic() - t0
    return (ttft if ttft is not None else time.monotonic() - t0), time.monotonic() - t0


_LOG_TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
_RE_SEG = re.compile(r"\[timing\] (.+?) ([\d.]+)s")
_RE_LLM = re.compile(r"\[timing\] llm (\S+) ([\d.]+)s")
_RE_TTFT = re.compile(r"\[stream\] \S*首字 ([\d.]+)s")
_RE_HITS = re.compile(r"L2 命中 (\d+) 条")


def read_log_window(path: Path, since: datetime, until: datetime) -> list[str]:
    """读 [since, until] 窗口内新增日志行（文件按 utf-8 写，行首是时间戳）。"""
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


def parse_window(lines: list[str]) -> dict:
    """把窗口内的日志行归并成该轮的分段字典。"""
    seg: dict[str, list[float]] = {}
    hits: int | None = None
    server_ttft: float | None = None
    for line in lines:
        m = _RE_LLM.search(line)
        if m:
            seg.setdefault(f"llm {m.group(1)}", []).append(float(m.group(2)))
            continue
        m = _RE_TTFT.search(line)
        if m:
            server_ttft = float(m.group(1))
            continue
        m = _RE_SEG.search(line)
        if m:
            seg.setdefault(m.group(1), []).append(float(m.group(2)))
        m = _RE_HITS.search(line)
        if m:
            hits = int(m.group(1))
    return {"seg": seg, "l2_hits": hits, "server_ttft": server_ttft}


def main() -> None:
    ap = argparse.ArgumentParser(description="TTFT 分段基线")
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--log", default=None, help="服务日志路径（默认 <repo>/data/logs/starforge.log）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（冒烟）")
    ap.add_argument("--sleep", type=float, default=1.5, help="题间缓冲秒（日志窗口隔离）")
    args = ap.parse_args()

    log_path = Path(args.log) if args.log else \
        Path(__file__).resolve().parents[3] / "data" / "logs" / "starforge.log"

    plan = QUESTIONS + [(r, q) for (r, q) in QUESTIONS[:HOT_REPLAY]]
    if args.limit:
        plan = plan[: args.limit]

    rows = []
    for i, (hint, q) in enumerate(plan):
        hot = i >= len(QUESTIONS)
        since = datetime.now()
        try:
            ttft, wall = ask(args.base, q, f"bench-{i:02d}")
        except Exception as exc:
            print(f"[{i:02d}] {'热' if hot else '冷'} {hint:8s} 失败：{exc}")
            time.sleep(args.sleep)
            continue
        until = datetime.now()
        time.sleep(args.sleep)  # 让尾部日志（评审/记忆）落盘进窗口
        win = parse_window(read_log_window(log_path, since, until))
        rows.append({"i": i, "hint": hint, "hot": hot, "q": q,
                     "ttft": ttft, "wall": wall, **win})
        srv = f"{win['server_ttft']:.2f}s" if win["server_ttft"] is not None else "-"
        print(f"[{i:02d}] {'热' if hot else '冷'} {hint:8s} 客户端首字 {ttft:6.2f}s · "
              f"服务端首字 {srv:>6s} · 整轮 {wall:6.2f}s · {q[:18]}")

    if not rows:
        print("没有成功的轮次")
        return

    def block(title: str, vals: list[float]) -> None:
        if vals:
            print(f"  {title:34s} n={len(vals):2d}  p50={pct(vals, 50):6.2f}s  "
                  f"p95={pct(vals, 95):6.2f}s  max={max(vals):6.2f}s")

    print("\n===== 汇总 =====")
    block("客户端首字（用户口径）", [r["ttft"] for r in rows])
    block("客户端整轮", [r["wall"] for r in rows])
    block("服务端首字", [r["server_ttft"] for r in rows if r["server_ttft"] is not None])
    block("冷轮 · 客户端首字", [r["ttft"] for r in rows if not r["hot"]])
    block("热轮 · 客户端首字", [r["ttft"] for r in rows if r["hot"]])

    # 分段聚合：所有轮的同名段合并
    segs: dict[str, list[float]] = {}
    for r in rows:
        for k, v in r["seg"].items():
            segs.setdefault(k, []).extend(v)
    print("\n-- 服务端分段（全部轮合并，同段多次调用都计入）--")
    for k in sorted(segs):
        block(k, segs[k])
    l2 = [r["l2_hits"] for r in rows if r["l2_hits"] is not None]
    if l2:
        print(f"  L2 命中分布：{sorted(l2)}")


if __name__ == "__main__":
    main()
