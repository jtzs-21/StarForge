# 阶段 8：冗余盘点与清理

> 起因是用户看到一条冥王星问答**没进记忆库**，问「为什么这个没写进记忆里？怎么又越改越差了」。
> 排查到一半，用户打断：「越改越复杂，先看看我们的项目有什么地方冗余的」——
> **这个打断是对的**。每次"修"都在加层，加层本身就是病征。于是停下来盘了一遍。
> 本文记两件事：那条记忆**为什么**没写进去（根因已定位，有硬证据），
> 以及盘出来的冗余（已按「能删的删，能改的改」清理）。净 **−230 行**。

## 一、冥王星那条为什么没进记忆库（已定位，非猜测）

### 结论

`memory_postprocess_node` 的决策 LLM 返回了 `save_type = "skip"`。**代码没有出错，
是提示词判它"不值得存"。**

### 证据

从 Redis checkpoint 里挖出当次的完整状态（`async-redis-saver` 的 namespace 是
per-subgraph 的）：

```
save_type     = skip
topic         = 冥王星探索最新进展
evidence_ok   = True
memory_high   = False
```

`evidence_ok=True` 说明**证据门控没拦它**（这一层是清的）。
`save_type=skip` → `route_after_memory_postprocess` 返回 `END` → 图直接结束，一次写入都没有。

### 根因

决策提示词里有一条致命判据：

```
2. 以下内容**不存**：短时效信息（日期/时间相关）、无意义闲聊、纯互动寒暄
```

它判的是**问题**（"…有什么最新进展吗？"）而不是**回答**。同一个回答文本，
换一种问法结果完全不同：

| 问法 | 决策（各 3 次） |
|---|---|
| "对冥王星的探索有什么最新进展吗？" | `skip` × 3 |
| "介绍一下新视野号" | `new` × 3 |

32 个会话、26 条决策里 **16 条是"决策 LLM 判不值"** —— 这是**既有的系统行为**，
不是本次或近期的回归。用户"越改越差"的体感来自另一个原因（见下）。

这条判据来自 commit `951a002`（2026-08-21）。

### 为什么一直没被发现

**`skip` 这条路径一行日志都不打。** 数据不写库、日志无输出、界面上只是"这次没存"，
完全静默。排查时只能去 Redis 里翻 checkpoint 才看出来。

**本次修复就一件事：让静默路径发声。**

```python
if save_type == "skip":
    logger.info("[memory] 决策不沉淀（%s）：%s", state.next,
                str(data.get("reason") or "").strip() or "未给理由")
```

**提示词本身没有改。** 改不改、怎么改（往 mem0 那套"按事实逐条判"对齐）是需要单独
决策的事，不该混在盘点里顺手做掉。

## 二、第二个真 bug：日志在说谎

排查时顺手核对了一次保存链路，发现：

`_write_items` 打的是 `logger.info("已沉淀 %d 条", len(items))` —— **拟写条数**，
不是**实写条数**。而 `save_research` 在 embedding 连接失败时只记一条 warning 就跳过该块，
返回 `None`。

实测（太阳耀斑那次）：**5 块全部因连接失败未写入，数据库里 0 条，日志报「已沉淀 5 条」。**
纯粹的谎报会让人排查时完全走错方向。

修法：`save_research` 改为**返回实际写入条数**，`_write_items` 打实数并在不完整时告警：

```
[memory] 沉淀不完整：拟写 5 条、实写 0 条（差额=5 为 embedding 失败）
[memory] 一条都没沉淀（主题「…」）—— 全部 embedding 失败
```

## 三、盘出来的冗余

### 3.1 最要命的一处：同名不同健壮度的 `_extract_json`

| | 位置 | 实现 |
|---|---|---|
| A | `eval/judgemodel._extract_json` | **健壮**：`strict=False` + 括号配对逐块 |
| B | `multiagent._extract_json` | **脆弱**：只剥 markdown 围栏 |
| C | `extraction._llm_extract` 内联 | **脆弱**：同上的复制品 |

**A 被评分器用，B/C 在 4 条生产关键路径上。** 模型在 JSON 后多写一句解释，
A 正常返回、B 抛 `JSONDecodeError`。也就是说：**评分器测的是健壮版，
被测对象跑的是脆弱版**，而两边名字一样，没有任何东西会红。

这 4 条路径、3 种死法：

| 路径 | 解析失败时的死法 |
|---|---|
| `supervisor_node` | `data["next"]` → `KeyError`，**整轮问答中断** |
| `memory_postprocess_node` | `json.loads` 抛错 |
| `_llm_working_memory` | `json.loads` 抛错 |
| `reviewer_node` | `json.loads` 抛错 |

修法：新建 `src/starforge/textutil.py`，**生产与评测共用一份** `extract_json`
（返回 `dict | None`），四处调用点各自兜底 —— 兜底方向由**各节点的语义**决定：

| 节点 | 解析失败时 | 理由 |
|---|---|---|
| `supervisor_node` | `chat` | 图上本就回落 chatbot，提前给出同一个值 |
| `memory_postprocess_node` | `skip` | 决策不明时保守不写（写错比漏写难发现） |
| `_llm_working_memory` | 抛 `ValueError` | 让调用方转规则更新；**不能返回空 dict**，那会清空已有工作记忆 |
| `reviewer_node` | 按"通过" | 解析不出来是**我们这边**的故障，不该把"回答有可补强之处"贴到用户回答末尾 |

顺带把 supervisor 的路由表提成 `_SUPERVISOR_ROUTES` 单一定义
（原先是提示词、合法性、映射三处各写一遍）。

### 3.2 跨"评分器/被测对象"边界的重复

同一个坑的第二例：`_bigrams` 在 `memquality`（度量）与 `extraction`（被测）各写一份，
包含度函数同样两份（`_contains` / `_containment`）。两份现在的行为**碰巧一致**，
但任何一边单独改动，**指标就不再测它声称测的东西，而且不会红**。

一并上移到 `textutil`。

### 3.3 死代码

| 删除 | 为什么它从没被执行过 |
|---|---|
| `dataset.BUCKET_OF` | 四档配比的"口径"常量，**没有任何代码读取它** —— 文档却把它当口径引用了三处 |
| `multiagent._TOOL_SUMMARY_MAX` | 注释声称是"结果摘要长度上限"，而 `_tool_summary` 从不返回原文，只回 `"完成"/"失败"/"找到 N 条"`，本就是短的 |
| `tools/search.StubProvider` | 测试替身，无人引用 |
| `middleware/logger.log_model_call` | 兼容别名，全仓无人 import |
| `tools/memory_tools.py`（整模块） | **没有任何代码注册它**（`agents.py` 只挂 nasa/observe/web 三组工具），却有一个测试专门养着它 |
| `memory_migrate.py`（整模块） | mem0 → Milvus 的一次性迁移工具，迁移早完成 |
| `src/starforge/eval-runs/`（散落备份） | `mem-migrate-2026-09-11T17-03-49/backup.json` 写在了 `src/` 里 |

配套的 `tests/test_memory_bugs.py::test_memory_save_forwards_sources` 也删了 ——
它守的回归在**活路径**上另有测试（`test_memory_persist.py::test_creator_worker_forwards_harvested_sources`）。

### 3.4 一处魔法数

```python
decay = 0.98 ** (age - DECAY_DAYS) ...   # DECAY_RATE = 0.02 就在旁边
```
改成 `(1 - DECAY_RATE)`。（`1 - 0.02 == 0.98` 在 IEEE754 下为 `True`，已核实。）

## 四、刻意**不**改的两处

| 不改 | 理由 |
|---|---|
| `extraction._llm_extract` 与 `agents._build_llm` 的构造函数重复 | 合并要给 `_build_llm` 加 `temperature` 形参，并让 `extraction` import `starforge.agents` —— **依赖方向反了**（agents 是搭 LangGraph 的上层）。省 3 行参数不值这个价。已在代码里写明这是**唯一**一处刻意留着的重复 |
| `parse_args` / `main` 在多个 CLI 里同名 | 不同命令的入口，不是冗余 |

## 五、本次**没做**的事（明确挂着）

1. **决策提示词未改**。往 mem0 那套"按事实逐条 ADD/UPDATE/DELETE/NONE、无整体否决"对齐，
   是独立决策（mem0 的 `DEFAULT_UPDATE_MEMORY_PROMPT` 明确写了
   "Do NOT let the request overshadow the facts"）。本次只让它**可见**。
2. **生产库里的 44 条测评种子**未清。`eval/runner.py:192-210` 的 `seed_memories`
   直调 `save_research`，绕过 `_MEMORY_PERSIST`，每跑一次 40 题就往生产集合追加一份。
   （`docs/agent-eval.md` §9 已写明"种子记忆——当前 v2 已不用"，即**机制已废弃但写入还在发生**。）

## 六、验证

```
309 passed, 1 warning in 47s
```

新增 4 条测试锁住**兜底行为本身**（`tests/test_memory_bugs.py` 缺陷 7）：
supervisor 解析失败/非法路由 → chat；记忆决策解析失败 → skip；
工作记忆解析失败 → 抛错（而不是返回空 dict 清空历史）。

`tests/test_judge_json.py` → `tests/test_textutil.py`：被测对象已不只是 judge 的，
文件随模块搬家（`git mv`，历史保留）。

## 七、文件

| 文件 | 改动 |
|---|---|
| `src/starforge/textutil.py` | **新增**：`extract_json` / `bigrams` / `bigram_overlap` |
| `src/starforge/multiagent.py` | 4 个决策节点补兜底 + `_SUPERVISOR_ROUTES` + 删死符号/死函数 |
| `src/starforge/extraction.py` | 删本地 `_bigrams`/`_containment` 与内联的脆弱解析 |
| `src/starforge/memory.py` | `save_research` 返回实写条数；`DECAY_RATE` 接进公式 |
| `src/starforge/eval/judgemodel.py` | 删本地 `_extract_json`（−58 行） |
| `src/starforge/eval/memquality.py` | 删本地 `_bigrams`，改用 `textutil` |
| `README.md` / `docs/memory-system.md` | 目录结构对齐（删 `memory_migrate.py`，加 `textutil.py`） |
| `docs/agent-eval.md` / `agent-eval-v2.md` | `BUCKET_OF` 口径与 `_extract_json` 位置更正 |
