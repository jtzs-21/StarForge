"""真实路径 A/B：同一个问题跑**生产图**，比较两版记忆策略的时效泄漏率。

**为什么需要它（而不是用 `memquality`）**：`memquality.write_fixture` 把**固定输入**
直接喂给压缩层，而生产是**实时生成**的复合回答。实测这个差异是决定性的 ——
`composite_request.yaml` 拿原代码跑得 0.9917、零泄漏，**根本测不出要修的问题**。

所以本模块跑完整主图（`safety_gate → team → compose → memory_postprocess → 压缩层`），
只改"压缩层提示词 + 写入侧闸门"这两个变量，其余全部真实。

**判定用 LLM judge，不用 `_EPHEMERAL_RE`**：要修的正是**语义时效**
（「木星为黎明前升起天体」里一个日期都没有）。拿那条正则当尺子会自我循环 ——
闸门用它、尺子也用它，测出来的只是"闸门有没有生效"，不是"记忆对不对"。
字面匹配作为**次要**的确定性信号一并记录。

**已知 judge 偏高**：它对日期过敏，会把「2024年10月14日欧罗巴快船发射」这类
**历史事实**也判成时效。所以输出里同时给 `literal_leak`，且结论应以**人工复核**
`flagged` 列表为准 —— 实测新代码臂 judge 报 17 条，逐条手核后全是误报。

用法：
    uv run python -m starforge.eval.ab_live --mode old --repeat 5
    uv run python -m starforge.eval.ab_live --mode new --repeat 5
"""
import argparse
import asyncio
import json
import sys
import threading
import time
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

import starforge.orchestration.multiagent as MA
import starforge.sources.memory as SM
from starforge.config import settings
from starforge.core.textutil import _EPHEMERAL_RE, extract_json
from starforge.eval.memquality import _flush_cache, sandbox
from starforge.orchestration.multiagent import build_multiagent, stream_answer

# 复合问题：一半是观测计划（天生时效），一半是科普（耐久）—— 与出事的那个同形。
DEFAULT_QUESTION = "今晚在中山几点能看到木星？顺便讲讲木星的伽利略卫星。"

# 本次改动之前那一版提示词（枚举式黑名单）。用来复现"改前"。
OLD_CREATOR_PROMPT = (
    "你是记忆创建专家。用户会给你一段研究回答，请**压缩成精炼摘要**后存入记忆库。\n"
    "务必保留：核心结论、关键数据、重要发现；能覆盖问题即可，**不要过度展开**。\n"
    "只写知识本身 —— 不要保留 Markdown 标题、列表符号、来源小节或 URL；\n"
    "不要写时效数据（日期、某点几分、今晚可见、月相、照明度、观测角度）。\n"
    "处理完后调用 memory_save(content=处理后内容, topic=主题) 工具存入记忆库。"
)

_JUDGE_RUBRIC = (
    "下面是系统从一轮天文问答里沉淀下来的**长期记忆**条目。长期记忆会被反复使用很多天。\n"
    "请逐条判断：它是否**只在某个具体时刻成立**，也就是「明天再看就不对了」。\n"
    "只有真值会随时间改变的才算时效。举例（仅示范判据，不是关键词表）：\n"
    "  时效：今晚 21:37 木星升起 / 当日值日星宿为心宿 / 木星为黎明前升起天体 /\n"
    "        当前高度角 52° / 本月月照 78% / 现在木星位于双鱼座\n"
    "  持久：木星是太阳系最大行星 / 大红斑是反气旋风暴 / 伽利略卫星用双筒望远镜可见 /\n"
    "        2025 年《PNAS》发表祝融号研究 / 木星自转约 10 小时一圈\n"
    '只输出 JSON：{"ephemeral_indices": [序号...], "reason": "一句话理由"}\n'
    "序号从 1 开始；一条都不是就返回空数组。"
)


def _apply_old_code() -> None:
    """恢复到本次改动之前：旧提示词 + 写入侧完全不过滤。"""
    from langchain.agents import create_agent
    from starforge.middleware.logger import make_model_log, tool_monitor
    from starforge.middleware.safety import safety_middleware
    from starforge.orchestration.agents import _build_llm
    from starforge.tools.memory_tools import memory_save

    MA.memory_creator_agent = create_agent(
        model=_build_llm(thinking=False), tools=[memory_save],
        middleware=[safety_middleware, tool_monitor, make_model_log("memory_creator")],
        system_prompt=OLD_CREATOR_PROMPT)
    SM.prefilter_for_memory = lambda content: (content, 0)


def _wait_memory_threads(timeout: float = 180.0) -> None:
    """等后台记忆线程跑完**再退出沙箱**。

    `memory_creator_node` 是 fire-and-forget（`threading.Thread(...).start()`），
    而 `M.COLLECTION` 是**模块级全局变量** —— 线程若在沙箱 teardown 之后才跑，
    它会读到还原后的**生产集合名**，把这一轮内容写进真实记忆库。
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not [t for t in threading.enumerate()
                if t is not threading.main_thread() and t.is_alive()]:
            return
        time.sleep(2)


def _judge(items: list[str]) -> list[int]:
    """LLM 判哪些条目是时效的。判不出来返回空数组（不阻断测量）。"""
    if not settings.judge_api_key or not items:
        return []
    from openai import OpenAI

    body = "\n".join(f"{i}. {s}" for i, s in enumerate(items, 1))
    try:
        client = OpenAI(api_key=settings.judge_api_key, base_url=settings.judge_base_url)
        resp = client.chat.completions.create(
            model=settings.judge_model,
            messages=[{"role": "system", "content": _JUDGE_RUBRIC},
                      {"role": "user", "content": body}],
            temperature=0.0, max_tokens=2048,
            extra_body={"thinking": {"type": "disabled"}},
            response_format={"type": "json_object"})
        data = extract_json((resp.choices[0].message.content or "").strip()) or {}
        return [int(i) for i in (data.get("ephemeral_indices") or [])]
    except Exception as exc:
        print(f"[warn] judge 调用失败: {exc}")
        return []


async def _run_graph(question: str, thread_id: str) -> str:
    graph = await build_multiagent(checkpointer=InMemorySaver())
    answer = ""
    async for ev in stream_answer(question, thread_id=thread_id, graph=graph):
        if ev.get("delta"):
            answer += ev["delta"]
    return answer


def run(mode: str, repeat: int, question: str) -> dict:
    """跑 repeat 轮，返回汇总。mode: "old"（改动前）| "new"（改动后/现状）。"""
    if mode == "old":
        _apply_old_code()
        print(">>> 旧代码：枚举式提示词 + 写入侧完全不过滤")
    else:
        print(">>> 新代码：原则式提示词 + 句级时效闸")

    runs: list[dict] = []
    for i in range(repeat):
        name = f"memq_ab_{mode}_{time.strftime('%H%M%S')}_{i}"
        _flush_cache()
        with sandbox(name) as S:
            answer = asyncio.run(_run_graph(question, f"ab-{mode}-{i}"))
            _wait_memory_threads()
            items = [m["text"] for m in S.list_research(limit=200) if m.get("text")]
        literal = [s for s in items if _EPHEMERAL_RE.search(s)]
        flagged = _judge(items)
        runs.append({
            "i": i, "answer_chars": len(answer), "n_stored": len(items),
            "literal_leak": len(literal), "judge_leak": len(flagged),
            "items": items,
            "flagged": [items[j - 1] for j in flagged if 1 <= j <= len(items)],
        })
        print(f"  run{i}: 存 {len(items)} 条 | 字面时效 {len(literal)} | judge 判时效 {len(flagged)}")

    total = sum(r["n_stored"] for r in runs)
    summary = {
        "mode": mode, "repeat": repeat, "question": question, "runs": runs,
        "total_items": total,
        "literal_leak": sum(r["literal_leak"] for r in runs),
        "judge_leak": sum(r["judge_leak"] for r in runs),
    }
    print(f"\n=== {mode}：{repeat} 轮，共存 {total} 条")
    print(f"    字面时效匹配：{summary['literal_leak']} 条"
          f"（{summary['literal_leak'] / max(total, 1):.1%}）")
    print(f"    judge 判为时效：{summary['judge_leak']} 条"
          f"（{summary['judge_leak'] / max(total, 1):.1%}）  ← 含已知误报，须人工复核")
    print(f"    逐条复核可用 `runs[i].flagged`；结果文件在下面。")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["old", "new"], required=True,
                    help="old=改动前（枚举式提示词+不过滤）；new=现状")
    ap.add_argument("--repeat", type=int, default=5, help="跑几轮（默认 5）")
    ap.add_argument("--question", default=DEFAULT_QUESTION)
    ap.add_argument("--out", default=None, help="结果 JSON 路径")
    args = ap.parse_args()

    summary = run(args.mode, args.repeat, args.question)
    out = Path(args.out) if args.out else Path(
        rf"C:\Users\彭先生\AppData\Local\Temp\ab_{args.mode}.json")
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
