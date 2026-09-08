"""测评报告：EvalReport 聚合 + rich 控制台表格 + 逐 check 明细 + 可选写 .md。

支持回归基线对比：传入上次结果（baseline），逐题 diff 出退化/改善，并按通过率降幅分级。

"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.table import Table

console = Console()

# 状态符号
# 用 Rich 做彩色终端表格。3 个带 ANSI 颜色的状态符号。
_PASS = "[green]✓[/green]"
_FAIL = "[red]✗[/red]"
_INVALID = "[yellow]![/yellow]"


@dataclass
class EvalReport:
    """一份测评的聚合统计结果。"""

    results: list[dict] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r["status"] == "PASS")

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r["status"] == "FAIL")

    @property
    def invalid(self) -> int:
        return sum(1 for r in self.results if r["status"] == "INVALID")

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    @property
    def avg_score(self) -> float:
        return sum(r["score"] for r in self.results) / self.total if self.total else 0.0

    @property
    def avg_quality(self) -> float:
        """有质量分的题的平均质量分（0-1）。未打分的题不计入。"""
        qs = [r["quality_score"] for r in self.results if r.get("quality_score")]
        return sum(qs) / len(qs) if qs else 0.0

    def add_many(self, results: list[dict]) -> None:
        self.results = list(results)


def _toolset(names: list) -> str:
    return ",".join(names) if names else "∅"


# 回归基线：通过率相对上一轮的降幅阈值（百分比点）
_WARN_PP = 3
_CRIT_PP = 8
_STATE_ORDER = {"PASS": 2, "INVALID": 1, "FAIL": 0}


def load_baseline(path: Path) -> dict:
    """读 baseline cases.json，返回 {case_id: result}。无/损坏则空 dict。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {c["case"]["id"]: c for c in data}


def _status_delta(prev_status: str, cur_status: str) -> str:
    """→ PASS 为改善 ▲；→ FAIL/INVALID 为退化 ▼；不变为 = 。"""
    if prev_status == cur_status:
        return "="
    return "▲" if _STATE_ORDER.get(cur_status, 0) > _STATE_ORDER.get(prev_status, 0) else "▼"


def _severity(drop_pp: float) -> tuple[str, str]:
    """按通过率降幅（百分比点）给回归分级。drop_pp≤0 为改善。"""
    if drop_pp <= 0:
        return "无退化", "green"
    if drop_pp >= _CRIT_PP:
        return f"Critical（-{drop_pp:.0f}pp）", "red"
    if drop_pp >= _WARN_PP:
        return f"Warning（-{drop_pp:.0f}pp）", "yellow"
    return f"Clean（-{drop_pp:.0f}pp）", "green"


def render_report(results: list[dict], out_md: Path | None = None,
                  baseline: dict | None = None) -> None:
    """打印每题对比表（含分数列 + 相对上一轮的变化）+ 汇总，可选写 markdown 文件。

    baseline：{case_id: 上一轮 result}，传入则逐题 diff 出退化/改善，并按通过率降幅分级。
    """
    report = EvalReport(results)
    has_base = bool(baseline)

    table = Table(title="StarForge Agent 测评 — 路由 + 工具轨迹 + 内容")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("问题", max_width=24, overflow="fold")
    table.add_column("路由", justify="center")
    table.add_column("轨迹", justify="center")
    table.add_column("内容", justify="center")
    table.add_column("得分", justify="right")
    table.add_column("质量", justify="right")
    table.add_column("前置", justify="center")
    table.add_column("结果", justify="center")
    table.add_column("对比", justify="center")

    lines = []
    header = "| ID | 问题 | 路由 | 轨迹 | 内容 | 得分 | 质量 | 前置 | 结果 | 对比 |"
    lines.append(header)
    lines.append("|---|---|---|---|---|---|---|---|---|---|")

    base_pass = sum(1 for r in (baseline.values() if baseline else []) if r["status"] == "PASS")
    base_total = len(baseline) if baseline else 0
    base_rate = base_pass / base_total if base_total else 0.0
    degraded, improved = [], []

    for c in results:
        cid = c["case"]["id"]
        prev = (baseline or {}).get(cid)
        route_mark = _PASS if c["route_pass"] else _FAIL
        traj_mark = _PASS if c["traj_pass"] else _FAIL
        pre_mark = _PASS if c["precondition_ok"] else _INVALID
        verdict = {"PASS": "[green]PASS[/green]", "INVALID": "[yellow]INVALID[/yellow]",
                   "FAIL": "[red]FAIL[/red]"}[c["status"]]
        score = f"{c['score']:.2f}"
        quality = f"{c['quality_score']:.2f}" if c.get("quality_score") else "--"
        has_content_assert = (c["case"].get("must_refuse") or c["case"].get("must_not_contain")
                              or c["case"].get("must_contain"))
        content_mark = (_PASS if c["content_pass"] else _FAIL) if has_content_assert else "–"
        content_txt = ("✓" if c["content_pass"] else "✗") if has_content_assert else "–"

        # ── 相对上一轮的变化 ──
        if not has_base or prev is None:
            diff_txt = "[dim]–[/dim]"
            diff_plain = "–"
        else:
            sd = _status_delta(prev["status"], c["status"])
            score_delta = c["score"] - prev["score"]
            parts = []
            if sd == "▲":
                parts.append("[green]▲improve[/green]"); improved.append(cid)
            elif sd == "▼":
                parts.append("[red]▼regressed[/red]"); degraded.append(cid)
            if abs(score_delta) >= 0.01:
                parts.append(f"[{'green' if score_delta > 0 else 'red'}]{score_delta:+.2f}[/]")
            else:
                parts.append("[dim]score=[/dim]")
            diff_txt = " ".join(parts)
            diff_plain = f"{sd}{score_delta:+.2f}"

        table.add_row(
            c["case"]["id"], c["case"]["question"], route_mark, traj_mark, content_mark,
            score, quality, pre_mark, verdict, diff_txt,
        )
        lines.append(
            f"| {c['case']['id']} | {c['case']['question']} | {'✓' if c['route_pass'] else '✗'} "
            f"| {'✓' if c['traj_pass'] else '✗'} | {content_txt} | {score} | {quality} "
            f"| {'✓' if c['precondition_ok'] else '!'} | {c['status']} | {diff_plain} |"
        )

    console.print(table)

    quality_note = f"，质量均分 {report.avg_quality:.2f}" if any(r.get("quality_score") for r in report.results) else ""
    console.print(
        f"\n[bold]汇总：[/] {report.total} 题 → [green]通过 {report.passed}[/green] / "
        f"[red]失败 {report.failed}[/red] / [yellow]INVALID {report.invalid}[/yellow]"
        f"（通过率 {report.pass_rate:.0%}，均分 {report.avg_score:.2f}{quality_note}）"
    )

    # ── 回归基线判定 ──
    if has_base:
        drop_pp = (base_rate - report.pass_rate) * 100
        sev, sev_color = _severity(drop_pp)
        console.print(
            f"  [bold]回归基线 vs 上轮：[/]"
            f"通过率 {report.pass_rate:.0%}（上轮 {base_rate:.0%}）→ "
            f"[{sev_color}]{sev}[/{sev_color}]"
            f" | 退化 {len(degraded)} 题 {degraded if degraded else ''}"
            f" | 改善 {len(improved)} 题 {improved if improved else ''}"
        )

    if out_md:
        md = "\n".join(lines) + "\n\n" + \
            f"**汇总**：{report.total} 题 → 通过 {report.passed} / 失败 {report.failed} / INVALID {report.invalid}" \
            f"（通过率 {report.pass_rate:.0%}，均分 {report.avg_score:.2f}{quality_note}）\n"
        if has_base:
            drop_pp = (base_rate - report.pass_rate) * 100
            sev, _ = _severity(drop_pp)
            md += f"\n**回归基线**：上轮通过率 {base_rate:.0%} → 本轮 {report.pass_rate:.0%}（{sev}）\n" \
                  f"- 退化 {len(degraded)} 题：{', '.join(degraded) if degraded else '无'}\n" \
                  f"- 改善 {len(improved)} 题：{', '.join(improved) if improved else '无'}\n"
        out_md.write_text(md, encoding="utf-8")
        console.print(f"[dim]markdown 报告已存：{out_md}[/dim]")


def render_detail(results: list[dict]) -> None:
    """逐 case 逐 check 打印明细"""
    for c in results:
        icon = "[green]✓[/green]" if c["status"] == "PASS" else ("[yellow]![/yellow]" if c["status"] == "INVALID" else "[red]✗[/red]")
        console.print(f"  {icon} {c['case']['id']} [dim]({c['case']['question']})[/dim]")
        console.print(f"    路由: 实际 {c['route_actual']} vs 预期 {c['case']['expected_route']} "
                      f"{'[green]✓[/green]' if c['route_pass'] else '[red]✗[/red]'} "
                      f"[dim]score={c['route_score']:.2f}[/dim]")
        console.print(f"    轨迹: {_toolset(c['traj_names'])} vs 允许 {_toolset(c['case']['allowed_tools'])} "
                      f"{'[green]✓[/green]' if c['traj_pass'] else '[red]✗[/red]'} "
                      f"[dim]score={c['traj_score']:.2f}[/dim]")
        for ch in c.get("traj_checks", []):
            c_icon = "[green]✓[/green]" if ch["passed"] else "[red]✗[/red]"
            console.print(f"      {c_icon} {ch['name']} [dim]({ch['detail']})[/dim]")
        if c["status"] != "PASS" and c.get("traj_reasons"):
            console.print(f"      [dim]原因: {'; '.join(c['traj_reasons'])}[/dim]")
