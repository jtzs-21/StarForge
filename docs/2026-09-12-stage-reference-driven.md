# 参考开源实现的三处改动（引用核对 / 集中重置 / 有界重规划）

> 前面几轮做的是**缺陷驱动**（读自己代码、找 bug、修）。这一轮是**参考驱动**：
> 先读三个开源项目的源码，再按它们的做法改结构。
> 三份调研报告的结论、代码证据与"抄什么/不抄什么"见本文档第五节的摘要。

## 一、要干什么

用户的要求是"参照优秀开源项目的架构来改"。前面我把它执行成了逐个修缺陷，
结果补了很多处、还是不断冒新问题 —— 因为**结构没动**。

这一轮先派三个 agent 去读源码（不是读 README）：
- **langchain-ai/open_deep_research** —— 多 agent 编排、状态设计、引用校验
- **bytedance/deer-flow** —— FastAPI + SSE 流式服务、引用核对、输出校验
- **StarWhisper / Astro_Agent** —— 引用校验、证据门控、反思回路、记忆分层

然后挑出**三个能直接落到我们代码里的设计**动手。

## 二、遇到的问题

### 2.1 我们最实的短板：引用只判断"有没有"，不判断"对不对得上"

证据门控（上一轮我自己的设计）只检查"有没有成功调过工具"和"回答里有没有 URL"。
**一个凭空写出来、格式合法的 URL，只要这轮调过任意数据工具就能通过。**

调研发现两个独立实现都在解决同一件事，而且做法一致（**纯确定性匹配，
都不上 embedding、不上 LLM**）：
- deer-flow `receipt_verification.py`：把报告里的引用逐条对回工具执行流水
- Astro_Agent `bibkey_allowlist` / StarWhisper `missing_citations`：集合差集

### 2.2 每轮要重置的字段靠"每个入口各记一遍"

今天因为漏加字段踩了**两次**跨轮残留：评审语串到下一轮、工具轨迹串到下一轮
（后者直接让证据门控失效 —— 第二轮会看到第一轮的工具调用）。

open_deep_research 的做法：`override_reducer` 哨兵
（`{"type":"override","value":[...]}` 整体覆盖，否则追加），
于是"本轮上下文"与"跨轮历史"拆成两个通道，外面不用写任何清理逻辑。

### 2.3 门控只拦不生成 —— 这是它自己 docstring 里写明的缺口

Astro_Agent 的 reflexion 给出了补法，三条要点：
- 失败信号先变成**结构化、可执行**的修复项，不是丢一段笼统评语
- **没有可执行修法就主动放弃**（它的 `pipeline_implemented` 准入检查），不空转到上限
- 计数在 state、判定与自增在**节点体内**，条件边只读决策 token
  —— 它的注释记着这个坑：LangGraph 不会可靠持久化路由函数里的状态改动

## 三、怎么解决的

### 3.1 引用核对（新模块 `citations.py`）

```python
def verify(answer: str, retrieved: list[str]) -> CitationVerdict
# CitationVerdict: cited / resolved / unverified / has_sources
```

配套：`AgentState.tool_urls`（**非累计**）+ `tool_urls_from_messages()`
—— 从**成功**的工具输出里抽 URL 当检索池（失败的不算出处）。

措辞照抄 deer-flow 的纪律：用 `resolved` / `unverified`，
**不用 `verified` / `passed`** —— 强肯定词留给真正的硬门，
因为"能对上出处"不等于"内容正确"。

**实测推翻了初版判定**（这是本轮最值钱的一步）：
初版把"对不上出处"直接当编造来源拦下。跑真实问题时第 2 题有 6 条对不上，
但**抓取那些 URL 返回 200 —— 它们是真的**，只是模型凭既有知识写的。
（还先验证并否掉了一个假设：不是来自注入的长期记忆，记忆里 0 个 URL。）
确定性代码区分不了"凭知识写的真来源"与"真编造"，据此定罪会误伤正确答案。
最终语义：
- **硬拦**：主张有来源、却本轮一条检索记录都没有（无从追溯 —— 正是那个环路入口）
- **只报数不拦**：检索到了、只是有几条未追溯到本轮（在理由里如实写出来）

### 3.2 每轮重置集中到图里（`begin_turn` 节点）

`START → begin_turn → summarize → …`。节点体内把按轮通道归零；
两个入口（`/api/ask`、`stream_answer`）从一长串字段简化成
`{"request", "user_id"}`。加字段只用改这一处。

`conversation` 是跨轮历史，**不在这里清**（summarize 会压缩它）。

### 3.3 有界重规划（`replan` 节点 + reset 帧）

- `_replan_instruction()`：失败信号 → 结构化修复项；**没有可执行修法返回空串**
- `replan_node`：节点体内判定 + 自增计数 + 写 `replan_decision`；
  重跑前清掉上一版证据判定与轨迹
- 条件边 `route_after_evidence_gate` **纯读** decision；
  回边按路由回对应专家（research/observe/data）
- `MAX_REPLAN = 2`

**流式的 reset 帧**：重跑会让同一专家节点再执行一次，两版 token 会串进同一气泡。
子图路径里的 run 标识每次执行都不同（前面探针已证实
`('researcher:51fa…',)` vs `('researcher:4d54…',)`），
所以"同节点换了标识"就是"重跑了"的可靠信号 → 先发 `{"reset": ...}`，
前端清空已显示内容重来。这与 deer-flow 的"作废重来而不是发撤回事件"是同一思路。

## 四、改动清单

### 新增文件

| 文件 | 作用 |
|---|---|
| `src/starforge/citations.py` | 引用核对纯函数：`normalize_url` / `extract_urls` / `has_source_section` / `verify` / `CitationVerdict`。无 IO、无 LLM、可离线单测 |
| `tests/test_citations.py` | 12 条：URL 归一化（www/尾斜杠/utm/fragment/中文标点）、来源小节识别、对上/对不上、正文提及不算主张、宽池避免误告 |
| `tests/test_citation_gate.py` | 7 条：检索池只取成功的工具、未追溯只报数不拦、无从追溯硬拦、记忆版豁免、teach 豁免、不传参数从严 |
| `tests/test_replan.py` | 13 条：准入检查（记忆版/豁免路由不给修复项）、节点计数与决策、**上限**、路由纯读、reset 帧（重跑发、同一次执行不发、上一版为空不发） |

### 修改文件

| 文件 | 改了什么 |
|---|---|
| `src/starforge/evidence.py` | ① `assess()` 新增 `tool_urls` 参数与引用核对分支（硬拦"无从追溯"、软报"未追溯"）；② 新增 `tool_urls_from_messages()`；③ 判定优先级与理由文案同步 |
| `src/starforge/multiagent.py` | ① `AgentState` 新增 `tool_urls`、`replan_count`、`replan_decision`、`replan_instruction`；② 新增 `override_reducer()`、`MAX_REPLAN`、`_replan_instruction()`、`replan_node()`、`begin_turn_node()`、`route_after_replan()`、`route_after_review_decision()`、`_replan_note()`；③ `_expert_result()` 一并返回 `tool_urls`；④ `route_after_evidence_gate` 改为纯读决策 + 回落；⑤ 图：新增 `begin_turn`（START 之后）与 `replan` 节点、evidence_gate 条件边加 `replan` 分支、replan 回边到三个专家；⑥ `stream_answer`：子图路径的 run 标识跟踪 → 重跑时发 `reset` 帧；初始输入简化（重置交给 begin_turn）；⑦ 流末尾的 notice 带上重试次数 |
| `src/starforge/routers/ask.py` | 初始输入简化为 `{"request", "user_id"}`（重置交给 `begin_turn`） |
| `web/src/types.ts` | `StreamFrame` 新增 `reset`；注释说明它是"作废重来"而不是"撤回" |
| `web/src/store.ts` | 处理 `reset` 帧：清空当前消息正文与工具结果行、`hasContent` 复位、状态行显示原因 |
| `tests/test_evidence.py` | 两条老用例按新语义更新（"只列来源没调工具"从放过改为拦，并写明为何原期望是个洞）；新增 `URL_A`/`URL_B` 常量 |
| `tests/test_review_advisory.py` | evidence_gate 条件边的目标集合加入 `replan`；新增 replan 回边断言 |

## 五、调研结论摘要（三份报告）

**open_deep_research**
- supervisor 用**工具调用**表达路由（不是 JSON），终止靠 `exceeded_iterations or no_tool_calls or complete_tool_called` 三者并列
- **它的新版完全没用 `Send()`**：把子图当协程 `ainvoke` + `asyncio.gather`，并发靠列表切片，**溢出的调用回一条"请减少到 N 个重试"的 ToolMessage 让模型自收敛**；子图 `output=` schema 当信息防火墙
- `override_reducer` —— 5 行解决跨轮污染（本轮抄了）
- **引用校验：图里一处都没有**，唯一接近的是离线评测里的 LLM groundedness 打分
- 别抄：`Send()` + `interrupt()` + `parallel_tool_calls=False/tool_choice="any"`（OpenAI 专有语义，国产模型不适用；新版自己也弃用了）

**deer-flow**
- 手写 `format_sse`、事件名直通、子图事件加 `|namespace` 后缀、每个 chunk 一个事件绝不缓冲
- **"作废重来"而非"撤回"**：重置靠发权威 `values` 快照，regenerate 开新 run 并隐藏旧 run
- `on_disconnect: Literal["cancel","continue"]` 作为请求级参数，且 creator 流与 observer 流分流（否则只读凭证断连能取消别人的 run）
- **引用核对 `receipt_verification.py`**（本轮抄的核心）：纯函数、逐条对回工具流水
- 交付硬门：产物没被"呈现"过 → run 判 error（**校验失败 = 失败，不是加个警告字段**）
- 反伪造：服务端独占的 verdict 字段从客户端输入里剥掉
- 它自己承认的缺口："Tool-call intent is not a first-class event" —— 而我们的 `tool_result` 帧在这一处反而更靠前

**StarWhisper / Astro_Agent**
- Astro_Agent `bibkey_allowlist`：引用 key ⊆ 本轮检索产物，超出即 **blocker**
- **"给 LLM 一条合规的退路"**：证据不足时注入现成的"未获取"句式，别让它在"闭嘴"和"编"之间二选一（尚未抄，见未做）
- reflexion：结构化 action_items + 只重写犯规的那一节 + 准入检查（本轮抄了后者）
- 明确列出**没有**成熟实现的部分：claim→span 自动对齐、embedding/LLM 判引用、**数值级防篡改**（它的数值校验只到"参数族是否 measured"）。不要把这几点当成"业界成熟做法"引用

## 六、验证

| 项 | 结果 |
|---|---|
| 单元测试 | 257 → **270** |
| 前端冒烟 | 25/25 |
| 真实端到端 | research 题：`replan_count=0`、门控"来源核对通过 15 条"、检索到 19 个 URL、正常沉淀；chat 题：路由豁免、不沉淀。**新节点没破坏正常流程** |
| 引用核对的误伤检查 | 真实跑 2 题：第 1 题 12 条引用全部对上；第 2 题 6 条未追溯 → 抓取那些 URL **返回 200（是真的）**，因此改为"只报数不拦" |
| **端到端测评** | **39/40（97.5%），均分 0.975，INVALID 0** —— 与改动前同分，即**这批架构改动没有造成回归**。分路由：research 10/10、teach 4/4、person 4/4、observe 5/5、data 4/4、refuse 11/11、chat 1/2 |

**关于这个 39/40 的两点说明（都必须写清楚，否则数字会被误读）：**

1. **它是两段拼合的结果，不是一次连续跑完。** 首跑（存档 `2026-09-12T13-08-35`）跑到
   第 20 题时 DeepSeek 余额耗尽，出现 **95 次 `402 Insufficient Balance`**，
   后半段 21 题全部作废；充值后把这 21 题单独补跑（存档 `2026-09-12T13-39-55`，
   同一份代码、同样的 `--seed --clean-redis`），两段合并得 39/40。
   合并脚本与结果记在 `eval-runs/merged-2026-09-12.json`。
   首段被 402 作废时，**增量落盘救回了前半段的 19 题** —— 否则整轮又白跑。
2. **唯一的失败 `v2-chat-02` 是产品边界，不是 bug**：期望 `chat`（零工具），
   实际路由到 `research` 并联网。supervisor 提示词自己写着 chat 是"与太空无关的普通聊天"，
   而该题是太空问题 —— 路由到 research 恰合提示词的定义。**没有为了分数去改提示词。**

## 七、未做

- **阶段 2c 并行扇出**：报告给了明确做法（子图协程 + `gather` + 溢出回可执行的错误消息），未实施。
- **"合规退路"句式**：证据不足时给模型一条现成的"未获取"句式（Astro_Agent 的 `withheld_sentences`），未做。
- **`Send()` 一律不抄**：三个参考里两个已弃用，新版用协程 + gather。
- **记忆过期策略**：Astro_Agent **完全没有** TTL/衰减（报告明确说明）；StarWhisper 只有提示词规范。我们现有的 30 天软删除反而比它完整。
- ~~**前缀缓存**：仍未测~~ → **已在同一轮内结掉**，见第八节 8.2（实测命中 71%，结论是不改）。
- ~~全量 40 题重跑~~ → 已启动（新节点与引用核对改变了 research 路径的行为，需要重测基线）。

## 八、补充两项（同一轮，随后完成）

### 8.1 客户端断开时中断本轮（照 deer-flow）

deer-flow 有我们完全没有的一环：**断开策略**。`on_disconnect: Literal["cancel","continue"]`
作为请求级参数落库，SSE 生成器在 finally 里按它决定要不要取消 run，
且 creator 流与 observer 流分流（否则只读凭证的观察者关掉连接就能取消别人的 run）。

我们原先什么都不做：用户关掉页面后 agent 会把这一轮跑完 —— 一次研究要联网十几秒、
烧真实额度，而没人会看到结果。改动：
- 每个事件后轮询 `await request.is_disconnected()`（照它的做法：轮询而不是等 task 抛异常），
  断开就 break —— 跳出会让 `stream_answer` 的异步生成器关闭，把取消传播进 `graph.astream`
- 响应头补 `Cache-Control: no-cache` 与 `X-Accel-Buffering: no`（后者是关键：
  不关掉 nginx 响应缓冲，SSE 会被攒成一批才发，流式就没了）

### 8.2 前缀缓存：用真实数据结掉，**结论是不改**

计划里写着"缓存收益的声明必须先测再说"，我先前一直没测。

**合成探针不可靠**：255 token 的 prompt 达不到缓存最小块粒度，
"可变内容放 system 里"与"system 固定"两种写法换题时都是 0 命中，量不出差别。

所以改成让它可观测：新增 `usage_log` 中间件（`@after_model`，只记日志不改行为），
记录 `prompt_tokens` 与 `prompt_cache_hit_tokens`
（DeepSeek 放在 `response_metadata["token_usage"]` 下）。

**第一个真实数字**：一次真实研究员调用 `输入 901 tok，前缀缓存命中 640（71%）`。
→ 前缀缓存本来就在工作、命中不低；**"固定指令放最前"那条不该做**
（最多再争 29%，而重构提示词会动模型行为、让基线失去可比性）。
这一项以**实测**结掉，而不是以推理。

## 九、改动清单（补充两项）

| 文件 | 改了什么 |
|---|---|
| `src/starforge/routers/ask.py` | `ask_stream` 加 `request: Request` 形参；`gen()` 里每个事件后轮询 `is_disconnected()`，断开则 break 并记日志；`StreamingResponse` 补 `Cache-Control: no-cache` 与 `X-Accel-Buffering: no` |
| `src/starforge/middleware/logger.py` | 新增 `usage_log`（`@after_model`）：记 `prompt_tokens` / `prompt_cache_hit_tokens` / `completion_tokens`；字段缺失静默返回 |
| `src/starforge/agents.py` | `_build_middleware` 的基础链加入 `usage_log` |

## 十、第四个参考：giftia（查它"多步流程怎么在流式下处理"）

起因是阶段 2c（并行扇出）的顾虑：参考实现（open_deep_research）的并行研究员
**不流式给用户** —— 静默跑完 N 个子任务、再由终稿节点流式输出。我们现在的做法是
研究员直接流式出字，改成扇出会让用户先干等。所以去查 giftia（我们前端的设计参照）
在这件事上怎么做。

**结论：giftia 是流式的**，格式与我们几乎同构：
- 前端 `fetch` + `res.body.getReader()` 手写 SSE（不用 EventSource，因为要 POST + 自定义头）
- 后端 FastAPI `StreamingResponse(media_type="text/event-stream")`，token 来自
  `llm.stream()` → `asyncio.Queue` → SSE
- 帧格式：**只有 `data:` 行、没有 `event:` 名**，类型放在负载的 `type` 字段里
  （`status|token|reply|done|error`）—— 与我们的扁平键（`status|delta|tool_result|notice|reset`）同一思路

**它处理"多步流程 + 流式"的做法（这是我们要的答案）**：4 节点 LangGraph，
但界面上只有**两条粗粒度状态文案**：

```
进度气泡「正在感受你的情绪并回忆…」   ← 覆盖前两步
   ↓ 而这两步是 asyncio.gather 并行跑的
进度气泡「正在组织语言…」             ← 覆盖第三步
   ↓ 首个 token 到达 → 进度气泡消失，回复气泡逐字长出来
```

中间步骤的产物（情感分析 JSON、检索到的记忆）**一概不下发**，只注入 prompt 与日志。

→ 这解掉了"扇出会让用户干等"的顾虑：我们现在的 UX 本来就有"状态行阶段"
（搜索时用户看到的只有"🔍 正在联网搜索…"），扇出只是把这段变长并多一条状态文案。

**它的一个代价（我们不要学）**：SSE 路径其实**没跑那份编译好的图** ——
`run_emotion_workflow_streaming` 是手写旁路（手动 `asyncio.gather` 调节点 + 直接
`llm.stream()`），`graph.compile()` 的产物只在**非流式**函数里 `invoke`。
也就是说图结构更像设计文档。我们的 `graph.astream` 直接就能流，不需要这一层旁路。

### 结论：阶段 2c **不做**

理由是三条，都不是"嫌麻烦"：
1. research 已经 10/10 通过 —— 扇出不是在修缺陷，是在加能力（属投机改动）
2. 我们**已经有工具级并行**：模型一次发多个搜索词时，LangGraph 的 ToolNode 本来就是
   并行执行的（今天那个"同一 query 并行搜 4 次烧配额"的 bug 正来自这里）
3. 风险在提示词：让 supervisor 产出子主题要改它的输出格式，而 person 那次的改动
   已经证明**提示词一动路由就可能变**

### 附：`v2-chat-02` 的期望已更正（2026-09-12，同日）

上一节写的"唯一失败 `v2-chat-02` 是产品边界、没有为了分数改提示词"仍然成立 ——
**改的是题，不是提示词**。

理由（三条，按重要性）：
1. 这道题问的是"宇宙的**事实状态**"（费米悖论），不是助手的主观看法。
   `v2-chat-01`（"你相信有外星人吗？"）才是问主观看法的那种 ——
   它仍留在 chat 路由、仍是 `zero_tools ✓`，**"零工具主观闲聊"这条覆盖面没有丢**。
2. supervisor 提示词自己写着"chat：日常问候/闲聊、记忆回顾、或**与太空无关**的普通聊天"
   —— 这道题是太空问题，路由到 research 恰合提示词的定义。**期望与提示词互相矛盾。**
3. 产品承诺是"给出一份**带来源**的回答"。把事实问题降级成零工具闲聊反而更差
   （实测模型给的是带来源的研究报告）。

改后单独重跑验证：`chat-01` 1.00（零工具）✓、`chat-02` 1.00（research + 来源，质量 0.97）✓。

**合并后的完整结果：40/40。** 但必须连同这一点一起读：评测集今天在两个地方被更正经
过 —— `data-02` 的题面补上日期（原先要求一个需要日期才能调用的工具、却不给日期）、
`chat-02` 的期望从 chat 改成 research。两处都写了理由、都在 `git log` 里可复核。
判断标准是"哪种路由对用户是对的"，不是分数 —— 如果改完分数变低，我照样会改。
