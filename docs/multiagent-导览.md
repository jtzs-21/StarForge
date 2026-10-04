# `multiagent.py` 导览

> 这份文档是**读代码的路线图**，不是代码的替代品。**以代码为准**，这里只回答
> 「这一段是干什么的、为什么长这样、改它要当心什么」。
>
> 文件约 2000 行。下面是**按文件顺序**走的，每段给出当前行号（会漂，按函数名找更稳）。

---

## 一句话架构

主图是个手写的 `StateGraph`，其中 `team` 这个节点内部跑**总指挥**（一个 `create_agent`），
七个专家是总指挥手里的**工具**。总指挥跑完，主图继续做**合成 → 评审 → 记忆沉淀**。

```
begin_turn → summarize → safety_gate ─┬→ refuse → END
                                       └→ team → compose ─┬→ END
                                                          ├→ reviewer → memory_postprocess
                                                          └→ memory_postprocess
                                  memory_postprocess → profile_updater ─┬→ memory_creator
                                                                        ├→ memory_updater
                                                                        └→ END
```

记忆加载没有独立节点：它在 `safety_gate` 节点内与门判定 **并行**（`gather` +
`to_thread`，见该节点 docstring）—— 串行时这两段合计 5.2~7.2s，是首字前最大的
固定开销。

---

## 一、文件地图

| 行号 | 段落 | 一句话 |
|---|---|---|
| 1–68 | 顶部常量与 import | 开关、协议常量、模块级单例 |
| 69–121 | `AgentState` / `TeamState` | 主图状态 / 总指挥那张图的状态 |
| 122–228 | `begin_turn` + 派生小工具 | 按轮重置、主题推导、路由判定 |
| 229–410 | `WorkerState` + 七个 `_prefix_*` | 专家"该看到什么对话" |
| 411–446 | `_TeamContext` | 把上面那套**在模型调用前**塞进去 |
| 447–514 | `_build_workers` | 造七个 `create_agent` 图 |
| 515–568 | `safety_gate` | 前置整句安全门 |
| 569–612 | `_today_text` | 给没有日期概念的节点注入当日历法 |
| 613–675 | `reviewer` | 只出建议、不打回 |
| 676–840 | 记忆沉淀四件套 | postprocess / creator / updater / profile |
| 841–962 | `summarize` / `load_memory` | 对话压缩 + 四级记忆加载（后者已并入 `safety_gate` 节点执行，函数仍在） |
| 963–1242 | **团队层** | 归属判据、交接工具、`declare_parts`、`_PlanStop` |
| 1243–1339 | `_build_team_graph` / `team_node` | 造总指挥、跑总指挥 |
| 1340–1406 | `_run_worker` / `_run_plan` | 并行路径 |
| 1407–1538 | `compose` | 把团队产出整理成一份答案 |
| 1539–1633 | checkpoint | Redis 持久化 + TTL + 压缩 |
| 1634–1703 | `_build_graph` / `build_multiagent` | 把主图拼起来 |
| 1704–1757 | 工具进度文案 | 工具名 → 给前端看的人话 |
| 1758–2014 | **`stream_answer`** | 流式输出与归属过滤 |

---

## 二、逐段说明

### 1–68 · 顶部

- `_MEMORY_PERSIST` + `set_memory_persistence()`：**评测用的开关**。关掉时记忆写入与画像
  写入都跳过 —— 否则跑一次评测会把测评答案沉淀进真实记忆库。
- 一堆协议常量：`MAX_SUBTASKS`、`TEAM_RECURSION_LIMIT`、`_WORKER_ROUTE`、`_TOOL_TO_WORKER`。
- **`_TOOL_TO_WORKER`** 值得记：`transfer_to_<worker>` → worker 名。`_read_transcript`
  把"一次工具调用"还原成"派了哪位专家"靠的就是它。

### 69–121 · 两个状态

- **`AgentState`（主图）**：pydantic 模型。字段分两类，**区别是能不能跨轮**：
  - `begin_turn_node` 每轮清的（`next`/`answer`/`subtasks`/…）→ 按轮；
  - `conversation`/`summary` → 跨轮历史，**不能清**。
  - 里面有个坑：多部分那两个字段**不能加 `operator.add`** —— 加了会让重置静默失效
    （reducer 算的是 `old + []`）。
- **`TeamState`（总指挥那张图）**：继承库的 `AgentState`，**白拿 `messages` 与 `jump_to`**。
  `jump_to` 是 `_PlanStop` 提前结束循环时写的通道。

### 122–228 · 重置与派生工具

- `begin_turn_node`：每轮开始**集中重置**。集中在这一处，加字段只改这里。
- `derive_topic`：LLM 偶尔不给主题时兜底（答案首个一级标题 → 问题前 15 字 → "未命名"）。
- `_is_loop` / `_current_route` / `_use_memory_agent` / `_memory_variant`：
  **"这一轮该怎么答"的几个判据**，被多处复用。
- `_history_text` / `_hist_field`：拼对话历史。**必须走它** —— 裸 `conversation` 会漏掉
  `summary`（压缩后的摘要）。

### 229–410 · 专家"该看到什么"

这一段是**专家提示词的组装层**，也是最容易改坏的地方。

- `WorkerState`：专家图的状态。**不复用 `TeamState`** —— 后者带托管通道，`create_agent`
  拒绝托管通道出现在输入 schema 里。
- `_prefix_*`（7 个，每个专家一个）：返回**这个专家该看到的完整消息列表**
  （几条 SystemMessage + 一条 HumanMessage）。
- `_task_text`：**这一轮交给专家的问题**。注意那条硬约束：**单部分一律用原始请求**，
  不用总指挥改写的那版 —— 改写会改变专家的工具行为（实测多调了一次日历工具）。
- `_researcher_sys` / `_shared_sys`：动态系统提示词（画像 + 记忆 + 历史）。

### 411–446 · `_TeamContext`

把上面那套在**模型调用前**塞进去的中间件。做三件事：换消息、换系统提示词、按需裁空工具表。

**同步与异步两个钩子都要实现** —— 库里 `before_model` 与 `abefore_model` 各自独立，
异步不会回落到同步。

### 447–514 · `_build_workers`

造七个 `create_agent` 图，`name=` 就是 worker 名（会盖在它产出的每条 AIMessage 上，
也是流式层判归属的依据）。五个研究型专家带工具；闲聊与安全守门员没有工具。

### 515–568 · 前置安全门

**在拆解与派专家之前**对整句请求判一次。必须是独立前置节点：总指挥那条提示词要同时
干三件事（安全、数部分、挑专家），实测稳不住"先判安全再拆解"。

**解析失败按 safe 放行** —— 解析不出来是我们这边的故障，不该拿它去拒一个正常问题。

### 569–612 · `_today_text`

给闲聊/评审这类**没有日期概念**的节点注入当日历法。不注入的话它会编一个"今天农历几号"。

### 613–675 · 评审

**只出建议、不打回。** 重跑会让研究员重新联网，而且被否决那轮的正文已经流出去、收不回。
所以评审只记日志 + 未通过时附在回答末尾。

### 676–840 · 记忆沉淀

四个节点，跑在**主图末尾**：

- `memory_postprocess_node`：一次 LLM 判定，产出 `save_type`（skip/new/update）+ `topic` + `profiles`。
- `memory_creator_node` / `memory_updater_node`：**只起线程**，真正的活在 `_*_worker` 里。
- `profile_updater_node`：把画像写进 SQLite。

**为什么拆成"节点 + 后台线程"**：沉淀要调 LLM（十几秒），不能拖慢回答。所以节点只负责
起线程就返回，主图立刻结束；线程在后台把记忆写完。

### 841–962 · 摘要与记忆加载

- `summarize_node`：`conversation` 达到 10 轮时压成摘要，保留最近一轮。
- `load_memory_node`：**四级**加载 —— L1 Redis 问答缓存 → L2 Milvus 记忆 → L3 搜索结果缓存
  → L4 联网（由 agent 自己决定）。放在总指挥**之前**，保证路由到谁都有记忆。

### 963–1242 · 团队层（本文件最核心的一段）

- **`_is_parallel_branch(path)`**：这条流式消息是否出自多部分并行。判据：命名空间第二段
  **不是 `tools`**（串行那条路的专家是被当工具调的）。
- **`_owner_of(path, meta)`**：这条消息出自哪个 agent。**首选读 metadata 的 `lc_agent_name`**，
  命名空间只作兜底。
- **`_read_transcript(messages)`**：还原本轮交接轨迹 `[{worker, task, answer}]`。
  一次交接 = 一条带 tool_call 的 AIMessage + 一条 ToolMessage。
- **`_worker_tool(worker, description)`**：把一个专家包成工具。**调它 = 派专家，返回值就是
  专家的答复**。
- **`declare_parts`**：多部分请求时由总指挥一次填全计划。⚠️ **它的 docstring 是模型可见的
  工具描述**，删它等于改提示词。
- **`_PlanStop`**：计划写好后让总指挥的循环停下。**只在 `plan` 有值时才跳** ——
  坏计划那条"回落成逐个交接"的路要留着。

### 1243–1339 · 总指挥

- `_build_team_graph`：`create_agent(model, tools=[...worker tools..., declare_parts], ...)`。
  ⚠️ `thinking=False` 是刻意的（开回思考实测更差）。
- `team_node`：跑总指挥，拿回 `plan` / `messages`。**`config` 必须原样传下去**，
  否则回调链断了、token 增量冒不到 `stream_answer`。
  - 有 `plan` → `_run_plan`（并行）；否则 `_read_transcript` 还原串行轨迹。

### 1340–1406 · 并行

- `_run_worker`：跑计划里的一个专家。
- `_run_plan`：`asyncio.gather` **同时**跑，收齐后按**计划顺序**交给 compose。
  **顺序不能按完成先后** —— `compose` 是拿 `subtasks[i]` 配 `subtask_answers[i]` 的，
  乱一个位置就会张冠李戴。
- `return_exceptions=True`：一个专家挂掉不影响其他人（那部分填 `_PART_FAILED`）。

### 1407–1538 · 合成

- `compose_node`：把团队产出整理成**一份**答案。
  - **单部分逐字用专家产出**，一个字不改（用户已在流式里逐字看过；评测特征词也锁在原文上）。
  - 多部分调一次 LLM 合成。**来源清单由代码确定性合并**，不交给模型 —— 漏抄一节会静默失败。
- `route_after_compose`：决定走评审还是直接沉淀（`observe`/`data`/`chat` 不过评审）。

### 1539–1633 · 会话 checkpoint

Redis 持久化 + 两层保留策略：`aprune` 压会话内部的历史快照、TTL 清真废弃的会话。
细节见 `docs/changes/2026-09-20-会话检查点与缓存.md`。

### 1634–1703 · 拼图

- `_build_graph`：把主图节点与边连起来，同时编译出团队子图存进 `_team_graph`。
- `build_multiagent`：挂 checkpointer 并编译。

### 1704–1757 · 工具进度文案

工具名 → 给前端看的人话（"🔍 正在联网搜索…"）。

### 1758–2014 · `stream_answer`

**给前端那条流式通道。** 产出 `{status}` / `{delta}` / `{tool_result}` / `{tool_time}` / `{usage}`。

按**归属**过滤：专家放行、总指挥永不放行、主图只有 `compose` 放行、记忆子 agent 永远排除。
**多部分请求**：中间专家的正文全部压制，只放行工具进度帧。

---

## 三、与「专家作为普通节点」的区别

这是这份文件改动最大的一处。**旧版每个专家是一个手写的节点函数**，长这样
（`d908bd3^` 的 `researcher_node`）：

```python
def researcher_node(state: AgentState) -> dict:
    profiles = load_profiles(state.user_id)          # ① 自己拼提示词
    ...
    sys_parts.append(_history_text(state))
    agent = researcher_agent_memory if _use_memory_agent(state) else researcher_agent  # ② 二选一
    result = agent.invoke({"messages": [                       # ③ 手工调
        {"role": "system", "content": "".join(sys_parts)},
        {"role": "user", "content": state.request},
    ]})
    for msg in reversed(result["messages"]):         # ④ 从消息里抠正文
        if msg.type == "ai" and msg.content: ...
```

**四个职责挤在一个函数里**：拼上下文、挑 agent、调用、抠结果。

现在的分工：

| 职责 | 旧版（普通节点） | 现在 |
|---|---|---|
| 拼上下文 | 节点函数里手写 | **`_prefix_*`** 返回消息列表，`_TeamContext` 在模型调用前塞进去 |
| 挑 agent | 节点里 `if` 二选一 | **`_memory_variant` + 中间件裁工具表**（提示词与工具一起换，不会不同步） |
| 调用 | 节点自己 `agent.invoke` | 总指挥**当工具调**（`_worker_tool`） |
| 抠结果 | 节点里反向扫消息 | `_read_transcript` 从 `tool_call ↔ ToolMessage` 配对 |

**实际差别**（不是风格问题）：

1. **专家是"图"而不是"函数"**。`create_agent` 图自带 model/tools 节点与自己的工具循环；
   旧版节点函数只是"调一次 agent 拿结果"，专家内部的工具往返对主图不可见。
2. **路由方式变了**。旧版专家是主图的**节点**，谁被跑到由图的边决定；现在是总指挥**挑工具**，
   被调用的专家在它自己的上下文里跑完、只把结果字符串交回去。
3. **上下文注入的位置变了**。旧版在主图节点里拼；现在在**模型调用前**用中间件换掉 ——
   所以"记忆回答版"能同时换掉提示词**和**工具表（旧版两处各决定一次，迟早不同步）。
4. **流式归属的判据变了**。旧版专家是子图节点，路径第二段就是专家名；现在专家是工具，
   路径第二段是**工具调用 id**，只能读 metadata 的 `lc_agent_name`。

**换来什么**：专家可以在**自己的上下文窗口**里跑完整的多轮工具循环，主图只看到结果。
**代价**：归属判据更依赖库的 metadata（`lc_agent_name`），不像路径那样是"我们自己拼的字符串"。
