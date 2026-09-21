# 从 langgraph-supervisor 迁到 subagents pattern

> 起因：日志里每建一次图就打一条 `create_react_agent` 弃用警告。查下去发现**我们站的库
> 官方已声明不再维护**。
>
> 与 `docs/README.md` 的约定一致：**记的是那次为什么这么改**，路径与结论只在那次成立，
> 看现状请以代码为准。

---

## 一、要解决什么问题

### 1.1 那条警告不是我们的代码

日志里每条消息（后降为每个进程一次）都会打：

```
LangGraphDeprecatedSinceV10: create_react_agent has been moved to `langchain.agents`.
```

**核过事实**：`src/` 里三处命中**全是注释**（解释这条警告从哪来），**没有一行调用**。
我们自己的 agent 全部是 `langchain.agents.create_agent`
（`orchestration/agents.py:8`、`orchestration/multiagent.py:25`）。

调它的是库内部：`langgraph_supervisor/supervisor.py:431`。**改不了 —— 除非不用这个库。**

### 1.2 库官方已声明不再维护

官方迁移指南原文：**"The `langgraph-supervisor` package is no longer actively maintained."**
官方 reference：*"for most use cases, we now recommend using the supervisor pattern directly
through tools rather than using this library"*。

硬数据（查自 PyPI）：最新版 **0.0.31，发布于 2025-11-19**（约 10 个月前），我们装的已是最新，
版本号仍是 0.0.x。

### 1.3 顺带能还掉三笔债

`docs/changes/2026-09-20-langgraph-supervisor-迁移.md` 记录了三处**为适配这个库**做的妥协：

| 妥协 | 当初为什么 | 迁移后 |
|---|---|---|
| 总指挥**必须关思考模式** | 库每交接一次塞一条**它自己拼的** assistant 消息，DeepSeek thinking 模式要求历史里每条 assistant 都是模型自己产出的 → 两条含一条伪造就必然 400 | 工具返回的是 `ToolMessage`，**没有伪造消息** → 约束的成因消失 |
| `task` 必须做成交接工具的**必填参数** | 库自带 `transfer_to_X` **不带参数**，任务只能写在助手消息正文里，模型常写过渡话 → 专家收到废话，**整链不报错** | `@tool` 签名天然带参数 → 变回自然设计 |
| 定制交接工具要**照抄库的 `_remove_non_handoff_tool_calls`** | 同一轮多个 tool_call 会 `INVALID_CHAT_HISTORY` | 普通工具调多个是正常的 → hack 消失 |

### 1.4 预期收益要说清：**不保证路由变准**

上一份迁移文档 §6.1 实测：换库后路由 **129/129 → 126/129**，漏的题**每轮都不一样**，
补救（判据搬进工具描述、开回思考模式）都失败。该文档自己的结论：

> 问题不在提示词措辞，在**机制** —— 旧版是**一次专一分类调用**，新版是让一个 react agent
> 在三件事之间顺便挑工具。

**subagents pattern 里总指挥仍然是个 react agent 挑工具**，所以这个漂移**可能持平、可能变好、
也可能变坏**。它不是本次迁移的目标，是**必须测量的风险**（见 §五）。

---

## 二、怎么发现的

### 2.1 先核事实：警告不是我们打的

`grep create_react_agent src/` 三处命中**全是注释**；`langgraph_supervisor/supervisor.py:431`
才是调用点。于是"消掉警告"= "不用这个库"。

### 2.2 查库的维护状态

官方迁移指南 + reference 两处原文（见 §1.2），加上 PyPI 的发布日期硬数据。

### 2.3 第 0 步 spike：三个未知，动生产代码之前先测

**两个未知猜错就要重写**，所以先写一次性脚本（离线、桩模型）实测。
实测过程中又冒出**第三个**：

| # | 未知 | 实测答案 |
|---|---|---|
| ① | `declare_parts` 的"从工具里提前结束 agent 循环"怎么做 | 见 §2.4 |
| ② | 流式的子图路径标签变成什么样 | 见 §2.5 |
| ③ | （实测中发现）`plan` 为什么落不进状态 | **必须给 `create_agent` 传 `state_schema`**，否则自造通道被静默丢弃 —— 第一版 spike 栽在这，差点得出"`return_direct` 也不行"的错误结论 |

### 2.4 ① 提前结束：四种写法只有一种能用

| 写法 | 结果 |
|---|---|
| (a) `Command(goto=END)`（**旧版就是这么写的**） | **直接抛异常** `Expected to have a matching ToolMessage in Command.update` |
| (b) `return_direct=True` + 返回字符串 | 循环停 ✓，但 **`plan` 落不进状态** ✗ |
| (c) middleware `wrap_tool_call` 返回 `Command(goto=END)` | **循环继续** ✗ |
| (d) `return_direct=True` + 返回 `Command(update={plan, messages})` | 停 ✓ 且 plan ✓ |

**但 (d) 还不够用**：`return_direct` 是**工具级静态属性**，坏计划也停 ——
而旧版有一条"模型填坏 → 不给计划、回落成逐个交接"的兜底，循环一停这条就没了，
`team_node` 拿到空轨迹 → `next` 回落 `chat` → **用户拿到空答案**。

第二次 spike 找到并实测了替代机制：**普通工具 + `before_model` 中间件跳 end**
（`hook_config(can_jump_to=["end"])`）。好计划停、坏计划照常继续 ✓。

源码佐证（读本地装好的库）：`langchain/agents/factory.py:1674-1681` —— **只有某个 tool 的
`return_direct=True` 时 `exit_node` 才进路由目标**；`factory.py:2011-2035` 的路由函数
**只看 `return_direct`，完全不看 `Command(goto=…)`**。

### 2.5 ② 流式归属：命名空间那条路断了

用真的 `astream(stream_mode=["messages","custom"], subgraphs=True)` 把每个事件的
`(path, langgraph_node, lc_agent_name)` 打出来。**实测形状**：

| 场景 | path | 旧判据会怎么判 |
|---|---|---|
| 串行专家 | `('team:x', 'tools:<tool_call_id>')` | 第二段是**工具 id**，不是专家名 → 正文被**全部静默丢弃** |
| 并行分支 | `('team:x', '1')` / `'2'` | — |
| 总指挥自己 | `('team:x',)` | — |
| 专家产出回流 | `('team:x',)` + `node == 'tools'` | 与流式正文**同一份内容**，不滤就重复一遍 |

**`create_agent(name=…)` 会把名字绑到它产出的每个 run 上**，metadata 里直接读得到
（`lc_agent_name`），**与嵌套层级无关** —— 这比解析命名空间稳得多。

### 2.6 ③ 一个反直觉的坑：不能给 worker 传父 config

`_run_worker`（并行那条路）**必须**传父 config（它在节点里手工调图，不传就换了回调链）。
但工具这条**反过来**：传了父 config → 子运行的 metadata 被父的 `lc_agent_name` **覆盖成
`supervisor`** → 专家的每个 token 都被判成总指挥而丢掉。

两种写法都"看起来合理"，**只有把裸事件 dump 出来才看得见**。

---

## 三、怎么解决的

### 3.1 三根柱子

| 柱子 | 旧（`langgraph-supervisor`） | 新（subagents pattern） |
|---|---|---|
| 专家怎么被调 | `create_supervisor(agents=[...])` + 库生成的交接工具（无参数）→ 定制成带 `task` 的 `transfer_to_X`，返回 `Command(goto=worker, graph=PARENT)` | `_worker_tool()` 把每个 worker 包成普通 `@tool`：**调它 = 跑该专家**，返回值就是专家正文 |
| 提前结束 | `declare_parts` 返回 `Command(goto=END)` | 普通工具写 `plan` + **`_PlanStop` 中间件**，只在计划有效时跳 end |
| 轨迹还原 | `_read_transcript` 扫"交接回执 + 交回回执"，靠 `__is_handoff_back` 与 `artifact.task` | 扫 `tool_call` ↔ `ToolMessage` 配对，任务在**工具参数**里 |

**顺带少掉三样**：`task` 必填的定制交接工具、从库源码抄来的"同轮多 tool_call 摘除"、
消息历史里伪造的 assistant 消息。

### 3.2 流式归属改写

- 归属：读 metadata 的 `lc_agent_name`（命名空间那条路**保留作兜底**，测试里手搓的事件用它）。
- 并行判据：`_is_parallel_branch` 从"第二段不是专家名、不是 supervisor"简化成
  **"第二段不是 `tools`"** —— 现在第二段只剩 `tools` / 任务序号两种可能。

### 3.3 几个"别顺手改"的地方

- **`thinking=False` 保持不动**。约束的成因虽消失，但上一轮实测过"开回思考更差
  （42/42/41，且复合题开始抛 `ValueError`）"。**是否开回思考是独立的一次实验** ——
  混在地基迁移里，变好变坏都归因不清。
- **`_run_plan` 的并行机制不删**。它不依赖那个库，且已有三条测试锁着并发/保序/失败隔离。
- **工具名保留 `transfer_to_<worker>`**。它已经写进 `_TEAM_EXPERTS` 的描述文本（专家之间
  互相点名），改名要连带改一批判据与断言，收益只是措辞更贴切。

### 3.4 一个必须给的参数

`TeamState` 从"自己写的 `TypedDict` + `remaining_steps`"改成**继承库的 `AgentState`**：
- `remaining_steps` 是 `create_supervisor` 的强制要求，且 `create_agent` **拒绝托管通道出现在
  输入 schema 里**（`Invalid managed channels detected in InputSchema`）—— 留着会构图时直接抛；
- 继承之后白拿 **`jump_to`** 通道，正是 `_PlanStop` 要写的东西。

---

## 四、改动了哪些文件

### 4.1 源码（1 个）

| 文件 | 改动 |
|---|---|
| `src/starforge/orchestration/multiagent.py` | 见下 |

具体分块：

| 位置 | 改动 |
|---|---|
| imports | 删 `create_supervisor` / `METADATA_KEY_*` / `_remove_non_handoff_tool_calls` / `RemainingSteps`；加 `hook_config`。`_meta()` 成为孤儿，一并删除 |
| `TeamState` | 改成继承 `LibraryAgentState`，去掉 `remaining_steps` |
| `_own_messages` | 简化成恒等（专家不再共享团队消息流，每次 `ainvoke` 都是全新的） |
| `_handoff_tool` → **`_worker_tool`** | 真正跑专家并返回正文；**不传父 config**（原因写进注释） |
| `declare_parts` | 去掉 `goto=END` / `graph=PARENT`，返回普通 `Command(update=…)` |
| **`_PlanStop`**（新增） | `before_model` + `abefore_model` 双钩子，`can_jump_to=["end"]` |
| `_read_transcript` | 重写成 tool_call ↔ ToolMessage 配对 |
| `_supervisor_final` | 简化（专家产出是 `ToolMessage`，天然不会被当成总指挥的话） |
| `_is_parallel_branch` / `_owner_of` | 判据改成实测出来的形状（见 §3.2） |
| `_build_team_graph` | 从 `create_supervisor(...)` 换成 `create_agent(...)` |
| `_build_graph` | `_team_graph` 不再 `.compile()`（`create_agent` 返回的**已经编译好了**） |
| 注释 | 把描述旧机制的注释逐处更正（`WorkerState` / `_build_workers` / `team_node` / `stream_answer` 等） |

### 4.2 测试（2 个）

| 文件 | 改动 |
|---|---|
| `tests/agent/test_compound_request.py` | 换掉旧协议的构造器；`_read_transcript` 6 条重写；交接工具 5 条改成 worker 工具；`declare_parts` 3 条改口径；**`_streaming_worker` 从手搓 `StateGraph` 换成真的 `create_agent` + 会流式的假模型**（手搓的图没有 `lc_agent_name`，测不到真实归属） |
| `tests/agent/test_stream_answer.py` | 事件构造器按实测形状重写；`_owner_of` 拆成"主判据读 metadata"+"兜底读命名空间"；新增**专家产出回流不许重复流出**的回归闸 |

### 4.3 依赖（2 个）

| 文件 | 改动 |
|---|---|
| `pyproject.toml` | 移除 `langgraph-supervisor>=0.0.31` |
| `uv.lock` | 重算：125 → **124** 包，**只掉 `langgraph-supervisor`**，无误剪 |

### 4.4 新增（1 个）

本文。

---

## 五、验证了什么 / 没验证什么

| 验证 | 结果 |
|---|---|
| `uv run pytest` | **305 passed** |
| 真跑复合题端到端（`/api/ask/stream` 那条路） | 完整流出，**中间片段出现次数 = 1**（无重复、无缺失），落库 16 条 |
| worker 内部的进度事件 | 正常到达（`🔭 正在计算天象…` / `tool_result` / `usage`）—— 证明**不传父 config 后回调链仍完整** |
| 记忆写入 / 检索 | 正常 |
| 依赖清理 | 只掉目标包，无其它被剪 |

### 5.1 路由稳定性：与历史水位持平

这是本迁移**唯一可能伤到用户**的地方，也是唯一必须在真实数据上量的。用**同一把尺子**：
`expected_route` 有值的 **43 道单路由题**（与上一份文档 §6.1 那个「43 题 × 3 轮」同一批题）。

| | 路由正确率 |
|---|---|
| 换库那次（上一份文档 §6.1，`langgraph-supervisor` 版，43 题 × **3** 轮） | **126/129 = 97.7%** |
| **这次（subagents pattern，43 题 × 1 轮）** | **40/41 = 97.6%** |

**差 0.1 个百分点 —— 实质上完全一致。**

**唯一错的那题是 `v2-single-01`（期望 `teach`，实际 `research`）** —— 与全量跑到
`v2-teach-01` 时那次波动**是同一类边界题**，正好印证上一份文档 §6.1 自己的结论：

> 漏的题**每轮都不一样** —— 是不可预测的漂移，不是某条边界画错

**两个必须一起说的限定**：

1. **样本量小一个数量级**：历史是 129 次判定，这次 41 次。这次能测出的差异下限约 5 个百分点 ——
   它证明的是**"没有塌方"**，不是"完全没变差"。
2. **分母是"真正判过路由的题"（41），不是总题数（43）**。有 2 题（`v2-research-08`/`09`）
   报 `APITimeoutError`，**模型调用根本没发出去**，路由无从谈起。
   ⚠️ **这个口径必须人工分**：评测自己分不清"答错了"和"没答成"（`run.py` 对连接类故障
   不做重试，直接记 FAIL）。**第一次跑这个探针时就栽在这** —— 18 题里 13 题报
   `APIConnectionError`，看起来像"路由正确率 5/18 = 28%"的塌方，实际是**限流窗口**，
   一条路由都没判过。**分批跑 + 批次间留间隔之后，连接错误降到 0。**

### 5.2 迁移前基线仍然是缺的

最初计划的"迁移前后各跑一次全量 57 题"**没有做成**：迁移前那份跑完 **11 题**就被叫停
（约 1.9 分钟/题）。所以像样的前后对比**只有那 11 题**，而它给出的净变化是 **0**
（10/11 → 10/11，其中一题换了一题，见下）。§5.1 那个数字是**与历史记录比**，
不是与本次迁移前比 —— 它跨越了中间几次改动，**严格说不能全归给这次迁移**。

那 11 题逐题看：`v2-research-07` FAIL→PASS（原因是"未列出来源 URL"，网络波动，与路由无关）；
`v2-teach-01` PASS→FAIL（**路由** `teach`→`research`）。**而 `v2-teach-01` 在 §5.1 那次
重跑里是 `teach` ✓ —— 上一处退化没有复现，是单次波动。**

> **教训**：拿**单次**跑出来的 1 题差异下结论会出错。这也是为什么这一节最终报的是
> 43 题的比率，而不是那 11 题的逐题差异。

## 六、未做 / 诚实声明

- **不保证路由变准**（见 §1.4）。
- **不动"总指挥关思考"**（见 §3.3）。
- **`uv sync` 会剪 venv**：本次它移除了 `spacy` 等一批包（`uv.lock` 里本来就没有）。
  记忆读写正常。但这说明**改完依赖要 `uv sync` + 真跑一次**，不能只看 `uv lock` 的 diff。

### 附：那行 `Failed to load spaCy full model` 到底要不要管

剪掉 spacy 之后日志里多了一行：

```
Failed to load spaCy full model: spaCy is not installed. Install it with: pip install mem0ai[nlp]
```

**查过三件事，结论是：不管它。**（记录下来，免得下次有人再查一遍）

1. **它是真的**：spaCy 缺失时 mem0 的 `extract_entities()` 直接 `return []`（静默降级）。
   实测——新建沙箱集合写一条记忆，实体表 **0 行**。
2. **但它从来就没工作过，不是这次剪坏的**：`uv.lock` 里 **0 处** spacy（本地那份是
   传递依赖留下的）；`en_core_web_sm`（模型）在 uv 缓存里**不存在**、`~/AppData/Local/spacy/`
   也不存在 —— 没有模型，`spacy.load()` 一样会失败。**换个干净环境克隆下来行为完全一样。**
   这次的 `uv sync` 只改了那条降级消息的**措辞**。
3. **它不影响检索**（最关键）：读 mem0 源码，`search()` 里出现的 "entity" **全是它对
   `user_id` / `agent_id` 的称呼**，**不是那张实体表** ——
   **实体表是只写不读的**，停更不影响回答质量、召回或排序。

另外它只在**进程内第一次**失败时打一次（`_load_failed_full` 缓存了失败），不是每条记忆打一次。

**那 186 行现存实体是哪来的**（顺便更正一个我先前的错判）：

我一开始只看了 8 条样本就写下"都是整句中文、英文 NER 抽不出这种"——**样本挑偏了**。
实际长度分布是「最短 3 / 中位 14.5 / 最长 100」，其中 **91/186 是 ≤12 字的短文本**，
而且**没有一行是记忆原文的拷贝** —— 它们确实是**被抽出来的**，不是别的路径塞的。

查证：

| | 结果 |
|---|---|
| `spacy` 进过 `uv.lock` 吗 | **进过**（`bf20141`、`8132e8b` 两次提交动过）→ 曾经是正式依赖 |
| `en_core_web_sm`（模型）在任何代码/配置里出现过吗 | **从没出现** |
| uv 缓存里有模型吗 | 没有 |

**所以当前这条代码路径不可能产出它们**（没有模型，`spacy.load()` 必然失败）。
最可能是**旧版 mem0 的实体抽取器**留下的 —— 现在这个 `spacy_models.py` 的文档字符串
自己写着 "Consolidates spaCy model loading into a single module"，说明是后来才合并成一条路的。

**结论**：实体表**不再有新写入**，现存那 186 行是历史产物。这一条是**验过的**（沙箱新建集合
写一条记忆 → 实体表 0 行；沙箱与生产同一条代码路径），不是推的。
