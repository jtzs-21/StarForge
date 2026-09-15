# 阶段 9：删除证据门控、引用核对、有界重规划

> 用户看到我在盘点冗余后说：「删掉 evidence 和 citations 这两个文件，我觉得不太需要。」
> 我核了一遍依赖后指出 `evidence.py` 是**唯一阻止无来源回答进长期记忆**的东西
> （它记着一个真实事故），并把选择摆出来。用户选了**两个文件全删**。
> 本文记录删了什么、附带删了什么、代价是什么，以及删除前后各验证了什么。

## 一、删了什么

| 删除 | 行数 | 原先做什么 |
|---|---|---|
| `src/starforge/evidence.py` | 141 | 判定回答有无外部依据（`evidence_ok`），无依据时拦下记忆沉淀 |
| `src/starforge/citations.py` | 145 | 核对回答里的 URL 是否来自本轮检索结果 |
| `multiagent.py` 的 replan 那一套 | ~60 | `MAX_REPLAN` / `_replan_instruction` / `replan_node` / `route_after_replan` / `_replan_note` |
| `evidence_gate_node` + `route_after_evidence_gate` | ~25 | 图上那一跳 |
| `AgentState` 的 6 个字段 | ~15 | `evidence_ok` / `evidence_reason` / `tool_names` / `tool_urls` / `replan_count` / `replan_decision` / `replan_instruction` |
| `stream_answer` 里的重跑丢弃逻辑 + `notice` 帧 | ~15 | `_cur_run` / `_emitted_runs` 与结尾的 `notice` |
| 测试 | 5 个文件 | `test_citations` / `test_citation_gate` / `test_evidence` / `test_evidence_gate_graph` / `test_replan` |

**replan 是连带删除的，不是单独决定的**：它由 `evidence_ok` 驱动，门控没了它就没有输入。

## 二、删除的代价（必须记住的一条）

`evidence.py` 的模块说明里记着一个**真实事故**，原文：

```
1. 研究员一次没联网（搜索失败、或模型自信地直接答），产出一篇无来源的报告；
2. memory_postprocess 只看"内容值不值得存"，不看来源 → 提炼 → 落库；
3. 下次同类问题 semantic_score ≥ 0.7 命中 → memory_high=True → 走禁用搜索的记忆版 agent；
4. 它又产出无来源内容 → 又落库。

一次没联网的回答，会把系统永久锁进"这一类问题不再联网"的模式。
真实事故：新疆观星那条记忆被反复引用，用户拿到的是过期数据（该主题已整体删除）。
```

**门控是唯一截断第 2 步的东西。删了它，这个环重新打开**，而且是慢慢积累、
不会报错的坏法。README 的图与说明里保留了一段醒目的提醒，指向本文。

删除后记忆写入路径上**没有任何确定性闸**，只剩 `memory_postprocess` 的决策 LLM。
（该决策 LLM 自己的问题见阶段 8 文档：它按**问题**而不是**回答**判，一条 3016 字的
实质性回答会被判 `skip`。）

## 三、顺带发现：`notice` 与 `reset` 帧现在没有产出方

- `notice` 原先只由证据门控产出；`reset` 只由有界重规划产出。两者都已删除。
- 但**前端仍在渲染/持久化这两个帧**（`web/src/components/MessageBubble.vue`、
  `web/src/store.ts`、`web/src/types.ts`），**冒烟脚本仍在自己注入 `notice` 帧**
  并在测它的渲染（`web/scripts/smoke.mjs`）。
- **本次没动前端** —— 那是一次独立改动，不该跟着后端一起顺手做。

## 四、删除前后的验证

| 验证 | 结果 |
|---|---|
| 单元测试 | **235 passed**（删除前 309；删掉 5 个测试文件 + 3 条不再成立的用例） |
| 旧 Redis checkpoint 还能加载吗 | **能**。2413 个 checkpoint 里 137 个仍带已删字段，`aget_state` 打开 `live-frames-2` 得到 15 个字段、**零残留旧字段** —— 旧会话可继续 |
| 真实端到端问答 | **通过**。「木星大红斑是怎么形成的？」24.5 秒、3016 字、无异常、无 `notice` 帧（符合预期） |

### 真实问答这一轮暴露的两件事

1. **研究员一次工具都没调**（`当前 2 条消息`、1 次模型调用、零工具帧），
   回答开头自称"本报告全部内容基于长期记忆整理，未联网检索"。
   —— 这是 `memory_high=True`（走了禁用搜索的记忆版 agent）的正常表现。

2. **这一轮里删除门控没有造成差异**：`memory_high=True` 时旧门控本来就豁免
   （"高置信命中长期记忆，来源为记忆库"），而该轮记忆决策又判了 `save_type=skip`。
   两件事叠加，结果与有门控时相同。

   所以**这次运行不能用来证明删除是安全的**，也不能用来证明它是危险的 ——
   它只是恰好没走到那条分支。真正会出差异的是「`memory_high=False` + 没联网」，
   那一类问题本轮没被覆盖。

## 五、文件

| 文件 | 改动 |
|---|---|
| `src/starforge/evidence.py` / `citations.py` | **删除** |
| `src/starforge/multiagent.py` | 删门控、replan、相关状态字段与图接线；`route_after_review_decision` → `route_after_expert`；`_expert_result` 去掉轨迹参数 |
| `src/starforge/tools/contract.py` | 模块说明里"失败仍算作证据"那段随门控删除而重写（哨兵本身保留，`stream_answer` 仍在用） |
| `src/starforge/middleware/safety.py` | `blocked_message` 的注释去掉"证据门控"引用（"不带 name"这条契约仍成立） |
| `src/starforge/eval/judge.py` | `must_have_sources` 豁免 memory_high 的说明改为"现在只有这一处" |
| `tests/test_review_advisory.py` | `_assert_edges` 改为断言新的直连接缝 |
| `tests/test_expert_prompt_assembly.py` / `test_safety.py` / `test_stream_answer.py` / `test_eval_memory_high_exemption.py` | 删掉依赖已删机制的用例，保留仍然成立的断言 |
| `README.md` | 图、设计说明、流式帧表、文件树、"已知行为"四处对齐 |
