"""StarForge 本地测评 CLI：重复/并发、历史重评、基线与 CI 门禁。"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

from starforge.eval.dataset import CASES, select_cases
from starforge.eval.experiments import build_metadata
from starforge.eval.report import EvalReport, compare_runs, gate_failures, render_detail, render_report
from starforge.eval.runner import EvalRunner, case_from_record, seed_memories, validate_rescore_records

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("starforge.eval")


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return number


def _rate(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("必须在 0–1 内")
    return number


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="StarForge 本地 Agent 测评（LangSmith/OpenEvals/AgentEvals）")
    p.add_argument("--ids", help="逗号分隔的 case id")
    p.add_argument("--limit", type=_positive, help="只跑前 N 题")
    p.add_argument("--mock", action="store_true", help="离线校验判定框架；不执行回答内容/质量评测")
    p.add_argument("--detail", action="store_true")
    p.add_argument("--seed", action="store_true", help="显式向记忆库写入种子（仅真实模式）")
    p.add_argument("--clean-redis", action="store_true", help="显式清理 qa/semantic/mem 缓存（不含会话）")
    p.add_argument("--out", type=Path, help="新的结果保存目录")
    p.add_argument("--concurrency", type=_positive, default=1)
    p.add_argument("--repeat", type=_positive, default=1)
    p.add_argument("--no-judge", action="store_true", help="跳过所有 LLM 裁判")
    p.add_argument("--min-quality", type=_rate, help="每条非拒绝题须完成三维评分且达到此分（0–1）")
    p.add_argument("--min-quality-coverage", type=_rate, default=0.0, help="完整质量评分最低覆盖率")
    p.add_argument("--min-pass-rate", type=_rate, default=1.0, help="最低通过率；未达标返回退出码 1")
    p.add_argument("--compare", type=Path, help="同数据集/判据版本的基线结果目录")
    p.add_argument("--rescore", type=Path, help="重评已有结果目录或 cases.json；不重新执行 agent")
    args = p.parse_args(argv)
    if args.min_quality is not None or args.min_quality_coverage:
        if args.mock or args.no_judge:
            p.error("质量门禁不能与 --mock/--no-judge 同用")
    if args.rescore and (args.mock or args.seed or args.clean_redis or args.repeat != 1):
        p.error("--rescore 保留原重复次数，不能与 --mock/--seed/--clean-redis/--repeat 同用")
    if args.mock and (args.seed or args.clean_redis):
        p.error("--mock 不允许 --seed/--clean-redis")
    return args


def flush_redis():
    """保留明确前缀的缓存维护入口，不影响会话。"""
    from starforge.core.cache import clear_caches
    deleted = clear_caches()
    logger.info("缓存清理完成：删除 %d 个键（含旧向量指针，不含会话）", deleted)


def _write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def persist(run_dir, meta, cases):
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "run_meta.json", meta)
    _write_json(run_dir / "cases.json", cases)
    _write_json(run_dir / "summary.json", EvalReport(cases).summary())


def main(argv=None):
    args = parse_args(argv)
    started = time.monotonic()
    out = args.out or (Path(__file__).resolve().parents[3] / "data" / "eval-runs"
                      / datetime.now().strftime("%Y-%m-%dT%H-%M-%S-%f"))
    meta, created_output = None, False
    try:
        ids = [s.strip() for s in args.ids.split(",") if s.strip()] if args.ids else None
        records, source_meta = None, None
        if args.rescore:
            source = args.rescore / "cases.json" if args.rescore.is_dir() else args.rescore
            source_metadata = source.parent / "run_meta.json"
            if source_metadata.exists():
                source_meta = json.loads(source_metadata.read_text(encoding="utf-8"))
            records = json.loads(source.read_text(encoding="utf-8"))
            validate_rescore_records(records, source_meta)
            available = {r["case"]["id"] for r in records}
            if ids and not set(ids) <= available:
                raise ValueError(f"重评记录未包含这些题：{sorted(set(ids) - available)}")
            if ids:
                records = [r for r in records if r["case"]["id"] in ids]
            if args.limit:
                selected = list(dict.fromkeys(r["case"]["id"] for r in records))[:args.limit]
                records = [r for r in records if r["case"]["id"] in selected]
            cases = list({r["case"]["id"]: case_from_record(r) for r in records}.values())
        else:
            cases = select_cases(CASES, ids)
            if args.limit:
                cases = cases[:args.limit]
        if not cases:
            raise ValueError("没有匹配的测评题")
        mode = "rescore" if records is not None else ("mock" if args.mock else "real")
        meta = build_metadata(cases, mode=mode, repeat=args.repeat, concurrency=args.concurrency,
            judge=not args.no_judge and not args.mock, min_quality=args.min_quality,
            min_pass_rate=args.min_pass_rate, min_quality_coverage=args.min_quality_coverage,
            seeded=args.seed, clean_redis=args.clean_redis,
            origin=str(args.rescore.resolve()) if args.rescore else None)
        baseline, baseline_meta = None, None
        if args.compare:
            baseline_meta = json.loads((args.compare / "run_meta.json").read_text(encoding="utf-8"))
            baseline = json.loads((args.compare / "cases.json").read_text(encoding="utf-8"))
            compare_runs([], [], meta, baseline_meta)  # 在任何付费执行之前拒绝不可比配置。
        out.mkdir(parents=True, exist_ok=False)
        created_output = True
        meta["status"] = "running"
        _write_json(out / "run_meta.json", meta)
        seen = set()

        def on_result(rows):
            # 每条只追加一次完整证据，避免每完成一题就重写此前所有大 trace。
            with (out / "cases.partial.jsonl").open("a", encoding="utf-8") as stream:
                for row in rows:
                    key = (row["case"]["id"], row.get("repeat", 1))
                    if key not in seen:
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        seen.add(key)

        runner = EvalRunner(mock=args.mock, on_result=on_result, concurrency=args.concurrency,
                            repeat=args.repeat, judge=not args.no_judge, min_quality=args.min_quality,
                            metadata=meta)
        if args.clean_redis:
            flush_redis()
        if args.seed:
            seed_memories()
        logger.info("开始 %s 测评：%d 题，结果目录 %s", mode, len(cases), out)
        results = runner.regrade(records, source_meta=source_meta) if records is not None else runner.run(cases)
        reasons = gate_failures(results, min_pass_rate=args.min_pass_rate,
                                 min_quality_coverage=args.min_quality_coverage)
        comparison = compare_runs(results, baseline, meta, baseline_meta) if baseline is not None else None
        meta.update(status="failed_gate" if reasons else "completed", gate_failures=reasons,
                    finished_at=datetime.now().astimezone().isoformat(),
                    elapsed_s=round(time.monotonic() - started, 4))
        persist(out, meta, results)
        _write_json(out / "experiment.json", runner.experiment)
        if comparison is not None:
            _write_json(out / "comparison.json", comparison)
        render_report(results, out / "report.md", gate_reasons=reasons, comparison=comparison)
        if args.detail:
            render_detail(results)
        logger.info("结果已写：%s", out)
        return 1 if reasons else 0
    except Exception as exc:
        logger.error("测评失败（%s）：%s", type(exc).__name__, exc)
        if created_output:
            meta.update(status="error", error_type=type(exc).__name__)
            _write_json(out / "run_meta.json", meta)
        return 2


if __name__ == "__main__":
    sys.exit(main())
