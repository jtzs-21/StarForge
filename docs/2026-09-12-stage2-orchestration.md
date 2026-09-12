# 阶段 2（部分）：证据门控 —— 断开"无来源 → 落库 → 禁止联网"的自我强化环

> 阶段 2 的完整范围是「证据门控 + 有界重规划 + `Send()` 并行扇出 + 反思回路」。
> 本次只做了**证据门控**（并且把它的地基——工具失败契约——一并修了）。
> 其余三项未做，原因见文末「未做」。

## 一、要干什么

原计划里这一项写的是"证据门控（不过 QA 不成稿）"。落到代码上就是一件事：

**回答没有真实外部依据时，不许写进长期记忆库。**

选它作为阶段 2 的第一步，是因为它在计划里被标为"证据门控"，但真正的问题比"门控"
严重得多——它是一条**闭环**。

## 二、遇到的问题

### 2.1 主线问题：这是一条自我强化环，不是一次性的坏数据

读 `multiagent.py` 时把因果链拉通，发现四步构成闭环：

```
① 研究员一次没联网（搜索失败，或模型自信地直接答）
   → 产出一篇没有来源的报告
② memory_postprocess 只判断"内容值不值得存"，不看来源
   → extraction 提炼 → save_research 落库
③ 下次同类问题 semantic_score ≥ 0.7 命中该记忆
   → memory_high = True
④ route_after_researcher 让专家走 researcher_agent_memory
   —— 那是**禁用搜索工具**的版本（enable_search=False）
   → 又产出无来源内容 → 回到 ①
```

关键在**第 ③④ 步**：一次失败不只是留下一条脏数据，而是让系统**此后不再联网查这类问题**。
错误会自己固化成策略。

真实事故可以印证：新疆观星那条记忆被反复引用，用户拿到的是过期数据
（该主题后来被整体删除）。

### 2.2 我第一版门控自己有个洞：失败的工具算成了证据

门控第一版提交后，我回头读工具层，发现判定依据取的是"工具名出现过"。
而搜索全挂时，工具返回的是 `搜索失败：…` 这样一段**普通文本**，
它仍然是一条名为 `search_web` 的 `ToolMessage` —— 门控判"调用过搜索"，放行。

于是最该被拦住的一种情况漏了：**搜索全挂 + 模型编造来源** → 假来源落库。

根因是失败没有契约，四种工具各写各的：

| 工具 | 失败时返回 |
|---|---|
| `search_web` | `搜索失败：{exc}` |
| `fetch_web_page` | `抓取失败：{exc}` |
| `observe_sky` | `观测规划失败：{exc}` |
| `nasa_apod` / `nasa_neo` | 没有 try/except，异常冒到 LangChain → **框架自己版本**的错误文本 |

最后一行尤其糟：判据会随框架版本变。

### 2.3 一个字段设计错了会让门控整个失效

`tool_names` 一开始我想用 `Annotated[list[str], operator.add]`（和其他列表字段一致）。
但图状态是按 thread 持久化的：**加了 reducer 就会跨轮累加**。第二轮的门控会看到
第一轮的工具调用，于是第二轮哪怕一次工具都没调，也会被判"有证据"——门控等于没有。

所以它必须是**非累计**字段：每轮只有一个专家节点运行，谁写谁覆盖。

### 2.4 顺带纠正一条写在代码注释里的错误结论

`multiagent.py` 里有一条注释，断言"框架无法按 node/tag 区分同名节点的重跑"，
并以此作为"评审只出建议、不打回"的理由之一。

我写探针实测了一下（`langgraph` 循环图，反复执行同一个节点）：

```
 step node     ckpt_ns                      content
    1 draft    draft:85b09da2-c7a7-5aaf-b44 '草案1'
    3 draft    draft:fe2aa92a-eb57-38e4-496 '草案2'
    5 draft    draft:aff55ef8-536b-cf3b-739 '草案3'
```

`metadata["langgraph_step"]` 和 `checkpoint_ns` **都能**区分第几次尝试。
**那条注释是错的**，重规划在流式下是可行的。这条结论没有直接产出代码，
但它决定了阶段 2b 该不该做——而"该不该做"正是最贵的判断。

## 三、怎么解决的

### 3.1 门控本体（`src/starforge/evidence.py`，新）

确定性判定，无 LLM、不触网、可离线单测。判定优先级（宽松优先，宁可放过也不误判）：

1. 不需证据的路由 / 记忆版回答 → 通过
2. 调过数据工具 → 通过（真去取过数据是最强信号）
3. 只列了来源没调工具 → 也通过（RAG 兜底场景）
4. 两者皆无 → **不通过**

**只对 `research` / `observe` / `data` 门控。** `teach` / `person` 的提示词允许讲既有
知识、记忆版明确允许来源标注"长期记忆"，追究外部来源会把正常行为判成失败。

图接线：6 个专家全部 → `evidence_gate` →（条件边）`reviewer` | `memory_postprocess`。
门控判否时 `memory_postprocess` 把 `save_type` 强制改写成 `skip`
（判 LLM 照常调用——画像要从它拿，而画像来自**用户本人说的话**，与回答有没有来源无关）。

### 3.2 只拦不重试（一个明确的设计选择）

门控**不重跑生成**。理由：

- 重跑要重新联网，20~30 秒，用户等待翻倍；
- 被否决那一轮的 token **已经流给前端了**，收不回（前端会把两轮回答串进同一气泡）。

"判定成败"与"生成更好的数据"是两件事，后者需要协议层配合（见「未做」）。

### 3.3 工具失败契约（`src/starforge/tools/contract.py`，新）

把失败收敛成一个显式哨兵：

```python
FAILURE_PREFIX = "【工具失败】"
def tool_failure(kind, exc, hint="") -> str   # 所有工具失败时都返回它
def is_failure(content) -> bool              # 只认这个哨兵
```

- 标记供代码判定，`hint` 供模型阅读（保留原措辞，行为不漂移）；
- `nasa_apod` / `nasa_neo` 补上 try/except，失败不再依赖框架的错误格式；
- 门控只认**成功**的调用。

### 3.4 两处必须显式重置

`refuse` 等提前结束的路径不会重写 `evidence_ok` / `tool_names`，
而状态按 thread 持久化 —— 不重置就会把上一轮的判定带到本轮。
`routers/ask.py` 与 `stream_answer` 的初始输入里都补上了这三个字段。

## 四、改动清单

### 新增文件

| 文件 | 作用 |
|---|---|
| `src/starforge/evidence.py` | 证据门控判定：`assess(route, memory_high, tool_names, answer)` → `(ok, 理由)`；`tool_names_from_messages()` 从 agent 返回的 messages 里取**成功**的工具名 |
| `src/starforge/tools/contract.py` | 工具失败契约：`FAILURE_PREFIX` / `tool_failure(kind, exc, hint)` / `is_failure(content)` |
| `tests/test_evidence.py` | 判定函数单测 14 条 |
| `tests/test_evidence_gate_graph.py` | 图接线单测 15 条（含"门控真的改变了沉淀行为"） |
| `tests/test_tool_contract.py` | 工具契约单测 15 条（每个工具失败时真的返回哨兵） |

### 修改文件

| 文件 | 改了什么 |
|---|---|
| `src/starforge/multiagent.py` | ① `AgentState` 加三个字段：`tool_names`（**非累计**，不加 `operator.add`，理由见 2.3）、`evidence_ok`、`evidence_reason`；② 新增 `_expert_result()` 统一 5 个专家节点的返回（答案 + 对话 + 本轮工具轨迹）；③ `chatbot_node` 显式清空 `tool_names`；④ 新增 `evidence_gate_node`；⑤ `memory_postprocess_node` 里证据不足时强制 `save_type="skip"`（判 LLM 照常调，画像照常提）；⑥ `route_after_researcher` → `route_after_evidence_gate`（改读 `state.next` 决定是否过评审）；⑦ 图接线：6 个专家 → `evidence_gate`，条件边分 `reviewer` / `memory_postprocess`；⑧ `stream_answer` 初始输入补三个字段的重置 |
| `src/starforge/routers/ask.py` | `/api/ask` 的初始输入补 `evidence_ok` / `evidence_reason` / `tool_names` 重置（`refuse` 等提前结束的路径不会重写它们） |
| `src/starforge/tools/web_tools.py` | `search_web` / `fetch_web_page` 的失败返回改用 `tool_failure(...)`，保留原有的模型提示语 |
| `src/starforge/tools/observe_tools.py` | 同上（`observe_sky`） |
| `src/starforge/tools/nasa_tools.py` | `nasa_apod` / `nasa_neo` **补上 try/except**（原先没有，异常冒到 LangChain 变成框架版本相关的错误文本） |
| `src/starforge/eval/runner.py` | 加 `on_result` 回调（每题判完回调一次，用于增量落盘） |
| `src/starforge/eval/run.py` | `out` / `meta` 提到前面构造；`persist()` 改为每题调一次 + 收尾再调一次 |
| `tests/test_review_advisory.py` | `_assert_edges` 的断言从"专家直连 reviewer"移到新接缝 `专家 → evidence_gate →(条件边) reviewer`；同时用 `route_after_evidence_gate` 做行为断言（observe/data/chat 不过评审，research/teach/person 过） |

## 五、最终成果

| 项 | 结果 |
|---|---|
| 新增测试 | 44 条（门控判定 14 + 工具契约 15 + 图接线 15） |
| 全量测试 | 228 通过（本轮开始时 115） |
| 用户可见变化 | 无来源回答末尾会附一条说明，前端如实展示 |
| 断开的环路 | 无来源内容不再落库，环路第 ② 步被截断 |

**测试有效性用突变检查验证**（把修复改回旧写法，确认测试真的会失败）：

| 突变 | 结果 |
|---|---|
| 清空 `EVIDENCE_ROUTES` | 4 条失败 |
| 摘掉 `save_type` 改写（门控不再拦沉淀） | 1 条失败 |
| 摘掉"跳过失败工具" | 3 条失败 |

## 六、未做（诚实声明）

- **有界重规划 / 反思回路**：技术上已探明可行（见 2.4），缺的是"被否决那轮的 token
  已经流给前端"的协议支持 —— 需要一个 `reset` 帧让前端丢弃已显示的内容。
- **`Send()` 并行扇出**：未做。
- **生产环境的 L1/L3 缓存未加时效分级**：实测发现一次没联网的回答可能让 agent
  认为"记忆已覆盖"从而跳过联网（第 11 题 `v2-teach-01` 就是这个机制，测评已隔离，
  生产未处理）。
