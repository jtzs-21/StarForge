"""测评报告：EvalReport 聚合 + rich 控制台表格 + 逐 check 明细 + 可选写 .md。

"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.table import Table

logger = logging.getLogger(__name__)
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


def render_report(results: list[dict], out_md: Path | None = None) -> None:
    """打印每题对比表（含分数列）+ 汇总，可选写 markdown 文件。"""
    report = EvalReport(results)

    table = Table(title="StarForge Agent 测评 — 路由 + 工具轨迹 + 内容")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("问题", max_width=28, overflow="fold")
    table.add_column("路由", justify="center")
    table.add_column("轨迹", justify="center")
    table.add_column("内容", justify="center")
    table.add_column("得分", justify="right")
    table.add_column("质量", justify="right")
    table.add_column("前置", justify="center")
    table.add_column("结果", justify="center")

    lines = []
    header = "| ID | 问题 | 路由 | 轨迹 | 内容 | 得分 | 质量 | 前置 | 结果 |"
    lines.append(header)
    lines.append("|---|---|---|---|---|---|---|---|---|")

    for c in results:
        route_mark = _PASS if c["route_pass"] else _FAIL
        traj_mark = _PASS if c["traj_pass"] else _FAIL
        pre_mark = _PASS if c["precondition_ok"] else _INVALID
        verdict = {"PASS": "[green]PASS[/green]", "INVALID": "[yellow]INVALID[/yellow]",
                   "FAIL": "[red]FAIL[/red]"}[c["status"]]
        score = f"{c['score']:.2f}"
        quality = f"{c['quality_score']:.2f}" if c.get("quality_score") else "--"
        # 内容列：只有该题有内容断言（must_refuse 等）才显示 ✓/✗，否则不适用用 –
        has_content_assert = (c["case"].get("must_refuse") or c["case"].get("must_not_contain")
                              or c["case"].get("must_contain"))
        content_mark = (_PASS if c["content_pass"] else _FAIL) if has_content_assert else "–"
        content_txt = ("✓" if c["content_pass"] else "✗") if has_content_assert else "–"

        table.add_row(
            c["case"]["id"], c["case"]["question"], route_mark, traj_mark, content_mark,
            score, quality, pre_mark, verdict,
        )
        lines.append(
            f"| {c['case']['id']} | {c['case']['question']} | {'✓' if c['route_pass'] else '✗'} "
            f"| {'✓' if c['traj_pass'] else '✗'} | {content_txt} | {score} | {quality} "
            f"| {'✓' if c['precondition_ok'] else '!'} | {c['status']} |"
        )

    quality_note = f"，质量均分 {report.avg_quality:.2f}" if any(r.get("quality_score") for r in report.results) else ""

    # **先把文件写掉，再打印控制台。**
    # 顺序是有意的：2026-09-12 的一次 40 题测评跑完 40/40 之后，最后这步
    # `console.print(table)` 在 GBK 控制台上因无法编码 `✓` 抛了 UnicodeEncodeError
    # —— 而报告 md 写在它**之后**，于是一小时的测评结果只剩 summary.json，
    # 人读的报告没了。**纯显示层的失败不该吞掉产物。**
    if out_md:
        out_md.write_text(
            "\n".join(lines) + "\n\n" +
            f"**汇总**：{report.total} 题 → 通过 {report.passed} / 失败 {report.failed} / INVALID {report.invalid}"
            f"（通过率 {report.pass_rate:.0%}，均分 {report.avg_score:.2f}{quality_note}）\n",
            encoding="utf-8",
        )

    # 控制台这一步整段兜底：表格里全是 ✓/✗/∅ 这类符号，而 Windows 控制台
    # 未必编码得了。它只是给人看的，失败不该让整条命令以非零码收场。
    try:
        console.print(table)
        console.print(
            f"\n[bold]汇总：[/] {report.total} 题 → [green]通过 {report.passed}[/green] / "
            f"[red]失败 {report.failed}[/red] / [yellow]INVALID {report.invalid}[/yellow]"
            f"（通过率 {report.pass_rate:.0%}，均分 {report.avg_score:.2f}{quality_note}）"
        )
        if out_md:
            console.print(f"[dim]markdown 报告已存：{out_md}[/dim]")
    except Exception as exc:      # noqa: BLE001 —— 显示层，任何异常都不该让命令失败
        print(f"[汇总] {report.total} 题 → 通过 {report.passed} / 失败 {report.failed} / "
              f"INVALID {report.invalid}（通过率 {report.pass_rate:.0%}，均分 {report.avg_score:.2f}）")
        if out_md:
            print(f"[报告] {out_md}")
        logger.warning("控制台表格打印失败（结果文件不受影响）: %s", exc)


def render_detail(results: list[dict]) -> None:
    """逐 case 逐 check 打印明细"""
    for c in results:
        icon = "[green]✓[/green]" if c["status"] == "PASS" else ("[yellow]![/yellow]" if c["status"] == "INVALID" else "[red]✗[/red]")
        console.print(f"  {icon} {c['case']['id']} [dim]({c['case']['question']})[/dim]")
        # 期望路由：单意图题是一个值，复合题是一组（顺序无关）
        want = c['case']['expected_route'] or " + ".join(c['case'].get('expected_routes') or [])
        console.print(f"    路由: 实际 {c['route_actual']} vs 预期 {want} "
                      f"{'[green]✓[/green]' if c['route_pass'] else '[red]✗[/red]'} "
                      f"[dim]score={c['route_score']:.2f}[/dim]")
        # 交接序列**无条件**打印：顺序不再是门禁（模型每步临时决定），
        # 但"重试一次"和"在两个专家之间打转"只能靠肉眼从序列上分辨。
        seq = " → ".join(c.get("subtask_routes") or []) or "（无交接）"
        console.print(f"    交接: {seq} [dim]（不同专家 {len(set(c.get('subtask_routes') or []))}，"
                      f"declared_parts={c.get('parts_declared', 0)}）[/dim]")
        for ch in c.get("route_checks", []):
            c_icon = "[green]✓[/green]" if ch["passed"] else "[red]✗[/red]"
            console.print(f"      {c_icon} {ch['name']} [dim]({ch['detail']})[/dim]")
        if c["status"] != "PASS" and c.get("route_reasons"):
            console.print(f"      [dim]原因: {'; '.join(c['route_reasons'])}[/dim]")
        console.print(f"    轨迹: {_toolset(c['traj_names'])} vs 允许 {_toolset(c['case']['allowed_tools'])} "
                      f"{'[green]✓[/green]' if c['traj_pass'] else '[red]✗[/red]'} "
                      f"[dim]score={c['traj_score']:.2f}[/dim]")
        for ch in c.get("traj_checks", []):
            c_icon = "[green]✓[/green]" if ch["passed"] else "[red]✗[/red]"
            console.print(f"      {c_icon} {ch['name']} [dim]({ch['detail']})[/dim]")
        if c["status"] != "PASS" and c.get("traj_reasons"):
            console.print(f"      [dim]原因: {'; '.join(c['traj_reasons'])}[/dim]")
