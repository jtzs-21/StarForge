"""记忆质量度量 CLI。

用法（项目根目录）：
    python -m starforge.eval.mem_run                    # 真实跑（调 LLM + judge），每条 3 次
    python -m starforge.eval.mem_run --repeat 1         # 快速看一次
    python -m starforge.eval.mem_run --mock             # 离线：不调 LLM，验证打分框架
    python -m starforge.eval.mem_run --out data/eval-runs/baseline
    python -m starforge.eval.mem_run --compare data/eval-runs/baseline/summary.json

跑在独立沙箱集合（memq_ 前缀）上，结束即 drop，不碰生产记忆库。
"""
import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from starforge.eval.memquality import (
    CRITERIA_VERSION, aggregate, load_fixtures, persist, run_fixture,
)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("starforge.eval.memory")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="StarForge 记忆质量度量")
    p.add_argument("--fixtures", help="逗号分隔的 fixture id 子集")
    p.add_argument("--repeat", type=int, default=3, help="每条重复次数（LLM 有随机性，默认 3 取均值）")
    p.add_argument("--mock", action="store_true", help="离线：跳过 LLM 与 judge，验证打分框架")
    p.add_argument("--no-judge", action="store_true", help="不调 judge，只用确定性项（按权重重归一）")
    p.add_argument("--keep", action="store_true", help="保留沙箱集合供检查（默认跑完 drop）")
    p.add_argument("--out", help="结果目录（默认 data/eval-runs/memq-时间戳）")
    p.add_argument("--compare", help="与基线 summary.json 对比，打印 delta")
    return p.parse_args()


def render(summary: dict, baseline: dict | None) -> None:
    """控制台表格。有基线时并排显示 delta。"""
    from rich.console import Console
    from rich.table import Table

    # 跨版本对比必须先拦住：cap_ok 依赖每个 fixture 的 max_items，
    # 版本一变，"同样是 0.9" 背后的判据已经不同了。不拦的话会静默打印一个
    # 无意义的 Δ，把 fixture 预算调整的收益记到提示词改动的账上。
    #{基线是 v1、当前是 v2 时}——
    if baseline:
        bver = baseline.get("criteria")
        if bver and bver != summary["criteria"]:
            print(f"!! 基线判据为 {bver}，当前为 {summary['criteria']} —— 两者不可比，已拒绝对比。")
            print(f"   请用同判据的基线（或显式确认差异来源后再手工比较）。")
            baseline = None

    c = Console()
    base_by_id = {r["id"]: r for r in (baseline or {}).get("by_fixture", [])}
    t = Table(title=f"记忆质量度量（{summary['criteria']}）", header_style="bold")
    t.add_column("fixture", style="cyan", no_wrap=True)
    t.add_column("均值", justify="right")
    t.add_column("极差", justify="right")
    if baseline:
        t.add_column("基线", justify="right")
        t.add_column("Δ", justify="right")
    t.add_column("失败闸", style="yellow")

    for row in summary["by_fixture"]:
        cells = [row["id"], f"{row['mean']:.3f}", f"{row['spread']:.3f}"]
        if baseline:
            b = base_by_id.get(row["id"], {})
            bm = b.get("mean")
            cells.append(f"{bm:.3f}" if bm is not None else "—")
            if bm is None:
                cells.append("—")
            else:
                d = row["mean"] - bm
                colour = "green" if d > 0.001 else ("red" if d < -0.001 else "dim")
                cells.append(f"[{colour}]{d:+.3f}[/{colour}]")
        gates = ",".join(g for g in row["gates"] if g) or "—"
        cells.append(gates)
        t.add_row(*cells)

    c.print(t)
    if baseline:
        bm = baseline.get("overall")
        d = summary["overall"] - bm if bm is not None else 0
        colour = "green" if d > 0.001 else ("red" if d < -0.001 else "dim")
        c.print(f"总分 [bold]{summary['overall']:.3f}[/bold]  "
                f"(基线 {bm:.3f}, [{colour}]{d:+.3f}[/{colour}])")
    else:
        c.print(f"总分 [bold]{summary['overall']:.3f}[/bold]")


def main() -> int:
    args = parse_args()
    ids = [x.strip() for x in (args.fixtures or "").split(",") if x.strip()] or None
    fixtures = load_fixtures(ids)
    if not fixtures:
        logger.error("没有匹配的 fixture（检查 datasets/memquality/*.yaml 与 --fixtures）")
        return 1

    print(f"记忆质量度量 {CRITERIA_VERSION}：{len(fixtures)} 条 fixture × {args.repeat} 次"
          f"{'（mock 离线）' if args.mock else ''}")

    per_fixture: dict[str, list[dict]] = {}
    cases: list[dict] = []
    for f in fixtures:
        print(f"  跑 {f.id} ({f.kind}) …", flush=True)
        runs = run_fixture(f, args.repeat, mock=args.mock,
                           use_judge=not args.no_judge, keep=args.keep)
        per_fixture[f.id] = runs
        for r in runs:
            cases.append({"fixture": {"id": f.id, "kind": f.kind, "topic": f.topic}, **r})

    summary = aggregate(per_fixture)
    baseline = None
    if args.compare:
        baseline = json.loads(Path(args.compare).read_text(encoding="utf-8"))
    render(summary, baseline)

    # 同 run.py：默认落到项目根的 data/eval-runs/，不写进源码包
    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parents[3] / "data" / "eval-runs"
        / f"memq-{datetime.now():%Y-%m-%dT%H-%M-%S}")
    persist(out, {
        "started_at": datetime.now().isoformat(),
        "mode": "mock" if args.mock else "real",
        "repeat": args.repeat, "judge": not args.no_judge,
        "fixtures": [f.id for f in fixtures],
    }, summary, cases)
    return 0


if __name__ == "__main__":
    sys.exit(main())
