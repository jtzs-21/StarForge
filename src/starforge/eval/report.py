"""测评报告：行为、质量覆盖率、重复波动、耗时和基线对比。"""

import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.table import Table

console = Console()


def _mean(values):
    return statistics.mean(values) if values else None


@dataclass
class EvalReport:
    results: list[dict] = field(default_factory=list)

    @property
    def total(self): return len(self.results)

    @property
    def passed(self): return sum(r["status"] == "PASS" for r in self.results)

    @property
    def failed(self): return sum(r["status"] == "FAIL" for r in self.results)

    @property
    def invalid(self): return sum(r["status"] == "INVALID" for r in self.results)

    @property
    def pass_rate(self): return self.passed / self.total if self.total else 0.0

    @property
    def avg_score(self): return _mean([r["score"] for r in self.results]) or 0.0

    @property
    def avg_quality(self):
        return _mean([r["quality_score"] for r in self.results if r.get("quality_score") is not None])

    def summary(self):
        quality_states = Counter(r.get("quality_status", "unknown") for r in self.results)
        eligible = [r for r in self.results if not r["case"].get("must_refuse")]
        complete = [r for r in eligible if r.get("quality_status") == "completed"]
        by_route, grouped = {}, defaultdict(list)
        for r in self.results:
            route = r["case"]["expected_route"] or "+".join(r["case"].get("expected_routes") or [])
            bucket = by_route.setdefault(route, {"total": 0, "pass": 0})
            bucket["total"] += 1
            bucket["pass"] += r["status"] == "PASS"
            grouped[r["case"]["id"]].append(r)
        by_case = []
        for case_id, rows in grouped.items():
            quality = [r["quality_score"] for r in rows if r.get("quality_score") is not None]
            by_case.append({"id": case_id, "n": len(rows),
                "pass_rate": sum(r["status"] == "PASS" for r in rows) / len(rows),
                "quality_mean": _mean(quality),
                "quality_std": statistics.pstdev(quality) if quality else None,
                "quality_spread": max(quality) - min(quality) if quality else None})
        return {"schema_version": 2, "total": self.total, "pass": self.passed,
            "fail": self.failed, "invalid": self.invalid, "pass_rate": self.pass_rate,
            "avg_score": self.avg_score, "by_route": by_route, "by_case": by_case,
            "quality": {"states": dict(quality_states), "eligible": len(eligible),
                "completed": len(complete), "coverage": len(complete) / len(eligible) if eligible else None,
                "avg_complete": _mean([r["quality_score"] for r in complete]),
                "avg_available": self.avg_quality},
            "performance": {"agent_mean_s": _mean([r["elapsed_s"] for r in self.results]),
                "judge_mean_s": _mean([r["judge_elapsed_s"] for r in self.results if "judge_elapsed_s" in r]),
                "evaluation_mean_s": _mean([r["evaluation_elapsed_s"] for r in self.results
                                            if "evaluation_elapsed_s" in r]),
                "usage": {k: sum((r.get("record") or {}).get("usage", {}).get(k, 0) for r in self.results)
                          for k in ("input_tokens", "output_tokens", "cache_read")}},
            "contaminated_by_memory": sorted({r["case"]["id"] for r in self.results
                if r["case"].get("stage") == "neutral" and r.get("memory_high")})}


def gate_failures(results, *, min_pass_rate=1.0, min_quality_coverage=0.0):
    if not results:
        return ["无测评结果"]
    summary = EvalReport(results).summary()
    reasons = []
    if summary["pass_rate"] < min_pass_rate:
        reasons.append(f"通过率 {summary['pass_rate']:.1%} < {min_pass_rate:.1%}")
    coverage = summary["quality"]["coverage"]
    if min_quality_coverage and coverage is not None and coverage < min_quality_coverage:
        reasons.append(f"完整质量评分覆盖率 {coverage:.1%} < {min_quality_coverage:.1%}")
    return reasons


def compare_runs(results, baseline, meta, baseline_meta):
    for key in ("schema_version", "dataset_hash", "criteria_version", "mode"):
        if not meta.get(key) or meta.get(key) != baseline_meta.get(key):
            raise ValueError(f"基线不可比：{key} 不一致或缺失")
    for key in ("judge", "min_quality"):
        if meta.get(key) != baseline_meta.get(key):
            raise ValueError(f"基线不可比：{key} 不一致")
    for key in ("criteria_hash", "judge_config_hash"):
        if not meta.get(key) or meta[key] != baseline_meta.get(key):
            raise ValueError(f"基线不可比：{key} 不一致或缺失")
    for package in ("agentevals", "openevals"):
        if meta.get("dependencies", {}).get(package) != baseline_meta.get("dependencies", {}).get(package):
            raise ValueError(f"基线不可比：评估器依赖 {package} 不一致")
    def index(rows):
        result = {(r["case"]["id"], r.get("repeat", 1)): r for r in rows}
        if len(result) != len(rows):
            raise ValueError("基线包含重复的 case/repeat")
        return result
    now, before = index(results), index(baseline)
    if now.keys() != before.keys():
        raise ValueError("基线不可比：题目/重复次数不同")
    pairs = [(now[k], before[k]) for k in now]
    quality = [a["quality_score"] - b["quality_score"] for a, b in pairs
               if a.get("quality_status") == b.get("quality_status") == "completed"
               and a.get("quality_score") is not None and b.get("quality_score") is not None]
    return {"pairs": len(pairs), "pass_rate_delta": EvalReport(results).pass_rate - EvalReport(baseline).pass_rate,
            "quality_pairs": len(quality), "quality_delta": _mean(quality),
            "agent_mean_delta_s": _mean([a["elapsed_s"] - b["elapsed_s"] for a, b in pairs])}


def render_report(results, out_md: Path | None = None, *, gate_reasons=None, comparison=None):
    report, lines = EvalReport(results), []
    table = Table(title="StarForge 测评（mock 仅校验判定框架；行为与质量分列）")
    for name in ("ID/次", "行为", "质量状态", "质量分", "门禁"):
        table.add_column(name)
    lines.extend(["| ID/次 | 行为 | 质量状态 | 质量分 | 门禁 |", "|---|---|---|---|---|"])
    for r in results:
        quality = f"{r['quality_score']:.2f}" if r.get("quality_score") is not None else "--"
        behavior = "PASS" if r.get("behavior_pass", r["overall_pass"]) else "FAIL"
        label = f"{r['case']['id']}/{r.get('repeat', 1)}"
        state = r.get("quality_status", "unknown")
        table.add_row(label, behavior, state, quality, r["status"])
        lines.append(f"| {label} | {behavior} | {state} | {quality} | {r['status']} |")
    summary = report.summary()
    q = summary["quality"]
    quality_text = f"{q['avg_complete']:.3f}" if q["avg_complete"] is not None else "无完整评分"
    coverage = f"{q['coverage']:.1%}" if q["coverage"] is not None else "不适用"
    note = (f"{report.total} 次 → PASS {report.passed} / FAIL {report.failed} / INVALID {report.invalid}；"
            f"通过率 {report.pass_rate:.1%}。完整质量均分：{quality_text}；覆盖率：{coverage}。"
            f"质量状态：{q['states']}。")
    lines.extend(["", note, "", "partial 仅含可评维度；skipped/failed 不充当零分，completed 的真实零分参与均值。"])
    if gate_reasons:
        lines.extend(["", "门禁失败：" + "；".join(gate_reasons)])
    if comparison:
        lines.extend(["", f"基线配对比较：{comparison}"])
    if out_md:
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    console.print(table)
    console.print(note, markup=False)
    if gate_reasons:
        console.print("门禁失败：" + "；".join(gate_reasons), style="red", markup=False)


def render_detail(results):
    for r in results:
        console.print(f"{r['case']['id']}/{r.get('repeat', 1)} {r['status']}", markup=False)
        for group in ("route_checks", "traj_checks", "content_checks"):
            for check in r.get(group, []):
                console.print(f"  {'✓' if check['passed'] else '✗'} {check['name']}: {check['detail']}", markup=False)
        if r.get("quality_error"):
            console.print("  质量评分：" + r["quality_error"], markup=False)
