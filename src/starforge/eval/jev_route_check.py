"""JEV zero-shot 路由评测：现网 7 类判据直接喂 TypeSafe API，量迁移准确率与延迟。

为什么要这把尺子：supervisor 首次路由 p50 3.55s 是首字前的关键路径第二大块
（`docs/changes/2026-10-05-基线口径修正与第二版配对基线.md` §四），而 JEV 的
System 1 choice 正是「定型选项 + 校准概率」的定型决策 —— 官方文档就有
patterns/intent-routing 配方（choice 分类 + 低 confidence 回落）。能否替换用
三个数说话：

1. **准确率**：中文判据零样本迁移（官方明说 CJK 弱于英文，不测只能靠信仰）；
2. **延迟**：单发 p50/p95，对照 supervisor 的 3.55s；
3. **confidence 分布**：决定「低置信回落 supervisor」的阈值放哪。

criteria 用 `_TEAM_EXPERTS` **原文**（key 从 worker 名换成路由标签）—— 测的是
「现网判据直接迁移」，不是「JEV 被调教后能多好」。复合题（expected_routes，
14 道）不进 choice，本轮只测单意图（expected_route，43 道）。

用法（.env 需有 `TYPESAFE_API_KEY`；key 从 https://console.typesafe.ai/keys 取）：

    uv run python -m starforge.eval.jev_route_check            # 全部单意图题
    uv run python -m starforge.eval.jev_route_check --limit 5  # 冒烟
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv

from starforge.eval.bench_ttft import pct
from starforge.eval.dataset import CASES, ROUTE_LABELS
from starforge.orchestration.multiagent import _TEAM_EXPERTS, _WORKER_ROUTE

API_URL = "https://api.typesafe.ai/v1/systemone"

# 与 _SUPERVISOR_PROMPT 同语义（「专家管什么、边界怎么分，写在工具描述里」），
# 不额外加料 —— 加了就是在测提示词工程，不是测判据迁移。
_INSTRUCTIONS = "把这句用户请求交给最合适的一位专家。判据与易混边界见各选项描述。"

# 复合判断的 noul 指令（v2）：v1 只抄了「同类只算一个意图」这半句，zero-shot 下
# 模型没有 7 类职责上下文，把「先查X再讲Y」都当成「都是天文=同类」——14 道复合
# 漏判 9。v2 把「同类」锚定到**专家类别**（现网 supervisor 本来就是看着这些
# 判据做拆分判断的，对齐它的信息量才算公平测试）。
_COMPOUND_INSTRUCTIONS = (
    "这句用户请求需要拆成多个部分、分别交给不同专家吗？判据："
    "两件事如果属于**不同类处理方式**——查资料写报告、讲故事做科普、算今晚哪看、"
    "取 NASA 数据、日常闲聊、安全拒绝——就是多个部分；"
    "只有两件事都是同一种处理方式（比如两句都是查资料）才算一个部分，不要凑数硬拆。"
)


def build_criteria() -> dict[str, str]:
    """现网 7 条路由判据 → choice criteria：key 用路由标签（评测/日志同源），值取原文。"""
    label_of = {worker: route for worker, route in _WORKER_ROUTE.items()}
    return {label_of[w]: desc for w, desc in _TEAM_EXPERTS.items()}


def build_payload(text: str, model: str, criteria: dict[str, str]) -> dict:
    """一题一发的请求体：state = 用户原话（单部分请求专家收的也是原话，同源）。"""
    return {
        "state": text,
        "model": model,
        "questions": {
            "route": {
                "type": "choice",
                "instructions": _INSTRUCTIONS,
                "criteria": criteria,
            }
        },
    }


def build_compound_payload(text: str, model: str) -> dict:
    """复合判断请求体：一个 noul —— P(这句是多部分)。"""
    return {
        "state": text,
        "model": model,
        "questions": {
            "is_compound": {"type": "noul", "instructions": _COMPOUND_INSTRUCTIONS}
        },
    }


def compound_label(noul: float) -> str:
    """noul 概率 → 标签；0.5 边界归 single（与现网 declared_parts 默认 1 同向：
    拿不准就当单部分走原路，少拆的代价是多部分被当单部分答，方向上更安全）。"""
    return "multi" if noul > 0.5 else "single"


def margin_of(probabilities: dict[str, float]) -> float:
    """top1 − top2：模型自己有多纠结。评测里错题 margin 低至 0.04（0.52/0.48
    几乎平分），比 confidence 更直接地暴露内部矛盾（评审第 1 条建议的信号）。"""
    vals = sorted((probabilities or {}).values(), reverse=True)
    return (vals[0] - vals[1]) if len(vals) >= 2 else 0.0


def scan_route_thresholds(rows: list[dict]) -> list[dict]:
    """覆盖率—准确率曲线：直答 = conf ≥ θ，只在直答区算准确率（纯函数）。

    「错误进入快路径数」是评审点名的指标 —— 生产上宁可降覆盖率也要它≈0。
    """
    done = [r for r in rows if not r.get("failed")]
    out = []
    for theta in (0.55, 0.70, 0.85, 0.95):
        hit = [r for r in done if r["confidence"] >= theta]
        ok = [r for r in hit if r["ok"]]
        out.append({"theta": theta, "covered": len(hit), "total": len(done),
                    "correct": len(ok), "wrong": len(hit) - len(ok),
                    "acc": (len(ok) / len(hit)) if hit else float("nan")})
    return out


def scan_compound_thresholds(rows: list[dict]) -> list[dict]:
    """复合灰区扫描：单意图证据 = noul ≤ θ 才可能直答（纯函数）。

    - **漏判残留**：复合题里 noul ≤ θ 的（会被误当单意图）—— 这是要压到 0 的风险；
    - **单意图被拦**：单意图题里 noul > θ 的 —— 只是丢直答机会，无害。
    """
    done = [r for r in rows if not r.get("failed")]
    multi = [r for r in done if r["expected"] == "multi"]
    single = [r for r in done if r["expected"] == "single"]
    out = []
    for theta in (0.2, 0.3, 0.5):
        out.append({"theta": theta,
                    "multi_leaked": sum(1 for r in multi if r["noul"] <= theta),
                    "multi_total": len(multi),
                    "single_blocked": sum(1 for r in single if r["noul"] > theta),
                    "single_total": len(single)})
    return out


def summarize(rows: list[dict]) -> dict:
    """逐题行 → 汇总统计（纯函数，供离线测试）。

    `failed`（请求本身失败）与 `wrong`（判错）分开计：前者是可达性问题，后者才是
    准确率问题，混在一起会让「网络挂了」看起来像「模型不行」。
    """
    done = [r for r in rows if not r.get("failed")]
    ok = [r for r in done if r["ok"]]
    confusion: dict[tuple[str, str], int] = {}
    for r in done:
        if not r["ok"]:
            confusion[(r["expected"], r["choice"])] = confusion.get(
                (r["expected"], r["choice"]), 0) + 1
    ms = [r["ms"] for r in done]
    return {
        "n": len(rows),
        "done": len(done),
        "failed": len(rows) - len(done),
        "correct": len(ok),
        "acc": len(ok) / len(done) if done else float("nan"),
        "confusion": confusion,
        "low_conf": [r for r in done if r["confidence"] < 0.5],
        "ms_p50": pct(ms, 50),
        "ms_p95": pct(ms, 95),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="JEV zero-shot 路由/复合判断评测")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（冒烟用）")
    ap.add_argument("--model", default="jev-1.13.0",
                    help="模型名（默认 pin 版本号：阈值对着特定版本的 confidence "
                         "分布调，浮动别名一漂曲线就失效）")
    ap.add_argument("--task", choices=("route", "compound"), default="route",
                    help="route=7 类路由 choice；compound=多部分 noul（全量 57）")
    ap.add_argument("--subset", choices=("single", "compound"), default="single",
                    help="route 的题集：single=43 单意图（默认）；"
                         "compound=14 复合题跑 choice（看它们的 conf，"
                         "判对=选中任一期望子路由）")
    ap.add_argument("--out", default="",
                    help="结果 JSON 落盘路径（默认 data/jev-eval/时间戳-task.json）")
    args = ap.parse_args()

    load_dotenv()  # .env → 环境变量（config 也会加载，这里显式做是为了单独跑脚本时不依赖 import 顺序）
    key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if not key:
        sys.exit(
            "缺 TYPESAFE_API_KEY：到 https://console.typesafe.ai/keys 创建，\n"
            "写进 .env（形如 TYPESAFE_API_KEY=tsk_xxx，.gitignore 已覆盖 .env）后重跑。"
        )

    criteria = build_criteria()
    if args.task == "route":
        if args.subset == "single":
            # 单意图题：expected_route 非空
            cases = [c for c in CASES if c.expected_route]
        else:
            # 复合题跑 choice：没有单一标准答案，「对」= 选中任一期望子路由，
            # 真正要看的是它们的 conf（低 → 靠低信回落就能兜住，不用单独问 noul）
            cases = [c for c in CASES if c.expected_routes]
        print(f"题数 {len(cases)} · 判据选项 {sorted(criteria)} · "
              f"task=route/{args.subset} · model={args.model}")
    else:
        # 复合判断：43 单意图（负样本）+ 14 复合（正样本）全量都进
        cases = list(CASES)
        n_multi = sum(1 for c in cases if c.expected_routes)
        print(f"题数 {len(cases)}（正 {n_multi} 复合 / 负 {len(cases) - n_multi} 单意图）"
              f" · task=compound · model={args.model}")
    if args.limit:
        cases = cases[:args.limit]
    print()

    rows: list[dict] = []
    with httpx.Client(timeout=30.0) as client:
        for i, c in enumerate(cases):
            # 期望标签只依赖题目本身，先算 —— 失败行也要带它，否则错题统计缺项。
            # route+compound 子集：展示成 "research+observe"，判对 = 命中子集。
            if args.task == "route":
                expected = (c.expected_route or
                            "+".join(sorted(c.expected_routes)))
            else:
                expected = "multi" if c.expected_routes else "single"
            t0 = time.monotonic()
            try:
                payload = (build_payload(c.question, args.model, criteria)
                           if args.task == "route"
                           else build_compound_payload(c.question, args.model))
                resp = client.post(
                    API_URL,
                    headers={"Authorization": f"Bearer {key}"},
                    json=payload,
                )
                resp.raise_for_status()
                body = resp.json()
                ms = (time.monotonic() - t0) * 1000
                noul = 0.0
                if args.task == "route":
                    ans = body["answers"]["route"]
                    choice = ans["choice"]
                    conf = float(ans.get("confidence") or 0)
                    probs = ans.get("probabilities") or {}
                    detail = f"conf={conf:.2f} m={margin_of(probs):.2f}"
                    ok = (choice == c.expected_route if c.expected_route
                          else choice in c.expected_routes)
                else:
                    noul = float(body["answers"]["is_compound"]["noul"])
                    choice = compound_label(noul)
                    # 「把握度」= 距 0.5 多远，让 low_conf（<0.5）语义在两种任务下统一
                    conf = max(noul, 1.0 - noul)
                    probs = {}
                    detail = f"noul={noul:.2f}"
                    ok = choice == expected
                row = {
                    "id": c.id, "expected": expected, "choice": choice,
                    "confidence": conf, "probabilities": probs, "noul": noul,
                    "ms": ms, "ok": ok, "failed": False,
                    "question": c.question, "model": body.get("model", ""),
                }
                mark = "✓" if row["ok"] else "✗"
                note = "" if row["ok"] else f" → 期望 {expected}"
                print(f"[{i:02d}] {mark} {choice:6s} {detail:12s} "
                      f"{ms:5.0f}ms  {c.question[:24]}{note}")
            except Exception as exc:  # 网络/HTTP/解析任一失败都只废这一题，不中断整轮
                ms = (time.monotonic() - t0) * 1000
                row = {"id": c.id, "expected": expected, "choice": "",
                       "confidence": 0.0, "probabilities": {}, "noul": 0.0,
                       "ms": ms, "ok": False, "failed": True,
                       "question": c.question,
                       "err": f"{type(exc).__name__}: {exc}"}
                print(f"[{i:02d}] FAILED  {ms:5.0f}ms  {row['err'][:80]}")
            rows.append(row)

    s = summarize(rows)
    print(f"\n===== 汇总 =====")
    print(f"  完成 {s['done']}/{s['n']}（请求失败 {s['failed']}）"
          f" · 准确率 {s['correct']}/{s['done']} = {s['acc']:.1%}")
    print(f"  延迟 p50={s['ms_p50']:.0f}ms p95={s['ms_p95']:.0f}ms"
          f"（supervisor 现网首调 p50=3550ms 对照）")
    print(f"  confidence<0.5 的题 {len(s['low_conf'])} 道"
          f"（低置信 → 回落 supervisor 的候选集）")
    if args.task == "compound":
        # 正负样本的 noul 分布 —— 分离度决定阈值好不好定（重叠带就是模糊区）
        def _dist(label: str) -> str:
            vals = sorted(r["noul"] for r in rows
                          if not r.get("failed") and r["expected"] == label)
            if not vals:
                return f"{label}: 无"
            return (f"{label} n={len(vals)} min={vals[0]:.2f} "
                    f"p50={vals[len(vals) // 2]:.2f} max={vals[-1]:.2f}")
        print(f"  noul 分布  {_dist('multi')} ｜ {_dist('single')}")
    if s["confusion"]:
        print("  混淆（期望→实际）：")
        for (e, p), n in sorted(s["confusion"].items(), key=lambda kv: -kv[1]):
            print(f"    {e} → {p}  ×{n}")
    wrong = [r for r in rows if not r.get("failed") and not r["ok"]]
    if wrong:
        print("  错题明细：")
        for r in wrong:
            top3 = sorted(r["probabilities"].items(), key=lambda kv: -kv[1])[:3]
            probs = " ".join(f"{k}={v:.2f}" for k, v in top3)
            print(f"    {r['id']} 期望 {r['expected']} → {r['choice']} "
                  f"conf={r['confidence']:.2f} [{probs}]  {r['question'][:30]}")

    scans: dict = {}
    if args.task == "route" and args.subset == "single":
        # 覆盖率—准确率曲线：θ 是什么才配当生产阈值，用这张表说话（评审第 1 条）
        scans["route"] = scan_route_thresholds(rows)
        print("  阈值曲线（直答 = conf ≥ θ；错入快路径必须 ≈0）：")
        for row in scans["route"]:
            print(f"    θ={row['theta']:.2f}  覆盖 {row['covered']}/{row['total']}"
                  f"  直答 {row['correct']}/{row['covered']} = {row['acc']:.1%}"
                  f"  错入 {row['wrong']}")
        done = [r for r in rows if not r.get("failed")]
        wrong_m = [margin_of(r["probabilities"]) for r in done if not r["ok"]]
        right_m = sorted(margin_of(r["probabilities"]) for r in done if r["ok"])
        if right_m:
            print(f"  margin(top1−top2)：对题 p50={right_m[len(right_m) // 2]:.2f}"
                  f"  错题={['%.2f' % m for m in wrong_m] or '无'}")
    elif args.task == "compound":
        scans["compound"] = scan_compound_thresholds(rows)
        print("  单意图证据阈值（noul ≤ θ 才可能直答）：")
        for row in scans["compound"]:
            print(f"    θ={row['theta']:.2f}  复合漏判残留 {row['multi_leaked']}/{row['multi_total']}"
                  f"  单意图被拦 {row['single_blocked']}/{row['single_total']}（只丢加速，无害）")

    if args.out:
        out_path = Path(args.out)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_path = Path(__file__).resolve().parents[3] / "data" / "jev-eval" / \
            f"{stamp}-{args.task}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        {"model": args.model, "task": args.task, "subset": args.subset,
         "summary": {k: v for k, v in s.items() if k != "confusion"},
         "confusion": [list(k) + [n] for k, n in s["confusion"].items()],
         "scans": scans, "rows": rows},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  结果已落盘 {out_path}")

    if s["failed"]:
        sys.exit(1)  # 只有请求失败算脚本失败；判错是数据，人看报告下结论


if __name__ == "__main__":
    main()
