"""StarForge 测评 CLI 入口。

- 默认真实调用 agent（跑 LLM + 搜索），逐题采路由 + 工具轨迹，输出 JSON 存档 + 控制台表格。
- --mock：离线跑（不触网不碰 LLM），秒级验证判定引擎/数据集正确性。

用法（项目根目录）：
    .venv/Scripts/python.exe -m starforge.eval.run [--seed] [--clean-redis]
    .venv/Scripts/python.exe -m starforge.eval.run --mock          # 离线验证框架
    .venv/Scripts/python.exe -m starforge.eval.run --ids observe-01,data-01
    .venv/Scripts/python.exe -m starforge.eval.run --limit 5
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from starforge.eval.dataset import CASES, select_cases
from starforge.eval.report import render_detail, render_report
from starforge.eval.runner import EvalRunner, seed_memories

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("starforge.eval")


# 用 argparse 建 CLI。7 个参数，你之前都见过：--ids（子集）、--limit（前 N 题）、
# --mock（离线）、--detail（逐 check 明细）、--seed（预置种子）、--clean-redis（清缓存）、--out（目录）。
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="StarForge 测评（路由 + 工具轨迹）")
    p.add_argument("--ids", help="逗号分隔的 case id 子集（调试）")
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 题")
    p.add_argument("--mock", action="store_true", help="离线模式：不触网不调 LLM，秒级验证判定引擎")
    p.add_argument("--detail", action="store_true", help="额外打印逐 check 明细")
    p.add_argument("--seed", action="store_true", help="先预置种子记忆（seeded 题依赖，仅真实模式）")
    p.add_argument("--clean-redis", action="store_true", help="跑前清空 qa/semantic/mem 缓存（仅真实模式）")
    p.add_argument("--out", help="结果保存目录（默认 data/eval-runs/时间戳）")
    return p.parse_args()


def flush_redis() -> None:
    """删掉 qa:*/semantic:*/mem:* 前缀的键，避免跨运行缓存"备忘录化"。"""
    from starforge.core.cache import _get_redis

    r = _get_redis()
    if r is None:
        logger.info("Redis 不可用，跳过缓存清理")
        return
    prefixes = ("qa:", "semantic:", "mem:")
    deleted = 0
    for prefix in prefixes:
        for key in r.scan_iter(f"{prefix}*"):   # scan_iter 逐条扫描，避免 keys * 一次性拉全量
            try:
                r.delete(key)
                deleted += 1
            except Exception:
                continue
    logger.info("缓存清理完成：删除 %d 个键（%s）", deleted, "/".join(prefixes))


# 写 JSON
def persist(run_dir: Path, meta: dict, cases: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")   # json.dumps(..., ensure_ascii=False) —— 不加这个，中文会被转成 \uXXXX 转义，没法读。
    (run_dir / "cases.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")

    passed = sum(1 for c in cases if c["status"] == "PASS")
    invalid = sum(1 for c in cases if c["status"] == "INVALID")
    failed = sum(1 for c in cases if c["status"] == "FAIL")
    by_route = {}
    for c in cases:
        # 复合题没有单值 expected_route（两者互斥），用它的路由集合分组
        r = c["case"]["expected_route"] or "+".join(c["case"].get("expected_routes") or ["?"])
        by_route.setdefault(r, {"total": 0, "pass": 0})
        by_route[r]["total"] += 1
        if c["status"] == "PASS":
            by_route[r]["pass"] += 1
    # **污染可见**：stage="neutral" 的题是"冷库题"（预期没命中记忆），跑了却 memory_high=True，
    # 说明长期记忆库里有同主题内容 —— 它来自**生产使用或其他轮次**，不是本轮。
    # `set_memory_persistence(False)` 只挡本轮写入，挡不住这些；而这类命中会让专家走
    # **禁用搜索**的记忆版 agent，行为与冷库题完全不同（实测：一道 research 题因此零工具、
    # 零来源）。报告里列出来，别让它静默改变结论。
    contaminated = [c["case"]["id"] for c in cases
                    if c["case"].get("stage") == "neutral" and c.get("memory_high")]
    if contaminated:
        logger.warning("冷库题被长期记忆污染 %d 道（结果仍有效但行为已偏离冷库场景）：%s",
                       len(contaminated), "、".join(contaminated))

    summary = {
        "contaminated_by_memory": contaminated,
        "total": len(cases), "pass": passed, "fail": failed, "invalid": invalid,
        "pass_rate": round(passed / len(cases), 3) if cases else 0.0,
        "avg_score": round(sum(c["score"] for c in cases) / len(cases), 3) if cases else 0.0,
        "by_route": by_route,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("结果已写：%s", run_dir)


def main() -> int:
    args = parse_args()

    ids = [x.strip() for x in (args.ids or "").split(",") if x.strip()] if args.ids else None
    cases = select_cases(CASES, ids)
    if args.limit:
        cases = cases[: args.limit]

    # 默认落到项目根的 data/eval-runs/（本文件在 src/starforge/eval/，故上溯四级）。
    # 不要用 Path(__file__).parent：那会把评测产物写进源码包，让 src/ 混入运行数据。
    out = Path(args.out) if args.out else Path(__file__).resolve().parents[3] / "data" / "eval-runs" / datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    meta = {
        "started_at": datetime.now().isoformat(),
        "mode": "real" if not args.mock else "mock", "num_cases": len(cases),
        "ids": ids, "limit": args.limit, "seeded": args.seed, "clean_redis": args.clean_redis,
    }
    runner = EvalRunner(
        mock=args.mock,
        # 每题落一次盘：跑到一半被 Ctrl-C / 余额耗尽 / 网络断掉时，已跑完的题还在。
        on_result=None if args.mock else (lambda rs: persist(out, meta, rs)),
    )

    if args.mock:
        # 离线：不初始化 graph，不碰 Milvus/Redis，纯判定
        logger.info("[MOCK] 离线模式：%d 题，不触网", len(cases))
        results = runner.run(cases)
        render_report(results)
        if args.detail:
            render_detail(results)
        return 0

    # 真实模式
    if args.clean_redis:
        flush_redis()
    if args.seed:
        seed_memories()

    logger.info("开始真实测评：%d 题（结果目录 %s，每题增量落盘）", len(cases), out)
    results = runner.run(cases)

    persist(out, meta, results)  # 收尾再写一次（含 summary/avg）
    render_report(results, out / "report.md")
    if args.detail:
        render_detail(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
