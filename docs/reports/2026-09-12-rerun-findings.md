# 重跑发现的三个问题（其中一个是我的断言写错了）

> 承接 [基线失败分析](2026-09-12-baseline-failure-analysis.md)。修完路由问题后重跑，
> 结果**冒出了新的"失败"** —— 逐个查完发现是三类完全不同的东西。
> 这一份只讲这三类。

## 一、要干什么

改完 person 边界 + `data-02` 题面后重跑 40 题，验证"改动是否真的修好了，
以及有没有改坏"。定向重跑 8 题时全过，所以预期是稳的。

## 二、遇到的问题

### 2.1 我的 `must_have_sources` 断言漏了一处豁免（**我的错**）

`v2-research-10` 被判失败，理由"未列出任何来源 URL"。查它的运行记录：

```
v2-research-10  memory_high=True  memory_hits=4  工具=[]
```

`memory_high=True` → 走**禁用搜索工具**的记忆版 agent。而那个 agent 的提示词
明确要求"来源一律标注'长期记忆'或省略" —— **按定义不可能有 URL**。

也就是说：我把一条**完全正常**的路径判成了失败。

更值得记的是根因：这条豁免 **`evidence.assess()` 里早就有了**
（"记忆版 agent 没有搜索工具，按定义不可能有工具调用；它的来源就是长期记忆"），
而我在数据集断言里加 `must_have_sources` 时**忘了镜像它**。
**同一条规则写在两处、只改了一处。**

### 2.2 搜索版 agent 留着"记忆够就别搜"的出口（**真产品缺陷**）

`v2-person-03` 这轮路由对了（person ✓），但**零工具调用**：

```
v2-person-03  memory_high=False  memory_hits=0  工具=[]
```

记忆**没有**覆盖、手里有搜索工具，却一次都没搜。查提示词找到了原因 ——
搜索版 agent 的提示词里有这么一条：

```
- 若长期记忆中已充分覆盖该问题且非时效性 → 直接用长期记忆回答，不要调用搜索工具
```

而这两个变体是**按 `memory_high` 二选一**的
（`researcher_node` / `science_teacher_node` / `celebrity_node` 三处都是
`_memory if state.memory_high else _search`）。搜索版只在"记忆**没有**充分覆盖"时
才被使用 —— 再告诉它"如果记忆够了就别搜"是**自相矛盾**的，
而模型据此误判"记忆够了"，于是真的一次都不搜。

同一轮里 `v2-research-01` 也没给出任何来源（它路由错了，走到 teach，但同样零来源）。

### 2.3 同一份代码、同一道题，两次跑结果不同（**测评的方差**）

`v2-person-03` 在定向重跑（12:00，已含 person 修复）里 **PASS、用了 2 个工具**，
在这一轮（12:30，**同一份代码**）里 **FAIL、零工具**。

这不是我改坏的，是**模型行为本身有随机性**（temperature 0.3）+ 2.2 那个出口
让"要不要搜"变成了模型的自由裁量。两者叠加的后果：
**单次 40 题跑出来的数字带有不确定性**，不能当成精确刻度用。

### 2.4 记忆库被"生产使用"污染而我一开始没看出来

`v2-research-10` 本轮 `memory_hits=4`，可它在基线那轮是 0 命中 —— 为什么变了？

因为**我自己**在两次跑之间做了一次实时验证（为了确认 `tool_result` 帧真的发出来了），
问了"2026年最近关于火星南极冰下液态水有什么新进展？"。那次的回答**被正常沉淀**进了
生产记忆库（5+10 条），下一轮测评碰到同主题的 `research-10` 就命中了。

关键认知：`set_memory_persistence(False)` 只挡**本轮**写入，
**挡不住生产使用或其他轮次留下的记忆**。而这类命中会让专家走**禁用搜索**的记忆版
agent —— 行为与"冷库题"完全不同，报告上却看不出来。

## 三、怎么解决的

| 问题 | 处理 |
|---|---|
| 2.1 豁免漏了 | `evaluate_content(case, answer, memory_high=...)`；`memory_high=True` 时 `has_sources` 记一条**通过**的 check（而不是直接跳过，这样报告里能看出"这次走了记忆版"）。并加一条测试**把两处规则钉在一起**：门控豁免时断言也必须豁免，谁改了一处忘了另一处就失败 |
| 2.2 自相矛盾的出口 | 搜索版文案改为"本次已判定长期记忆**未充分覆盖**，**必须先调用 search_web 取到真实资料**"。三段文案提成模块常量 `_RESEARCH_SEARCH_NOTE` / `_TEACH_SEARCH_FLOW` / `_CELEB_SEARCH_FLOW`（**编译后的 agent 取不到提示词文本，不提就无法测**），黑名单 `SEARCH_VARIANT_FORBIDDEN` 供测试断言 |
| 2.3 方差 | 不改（不能靠调参压方差）。**如实记录**：单次 40 题的数字带不确定性，同题可能因"这次有没有搜"而翻转。要精确刻度得加 `--repeat N`（像 memquality 那样），本轮未做 |
| 2.4 污染 | ① `summary.json` 新增 `contaminated_by_memory`：列出 `stage="neutral"` 却 `memory_high=True` 的题号，并在控制台告警 —— **让污染可见，而不是静默改变结论**；② 删掉我自己验证时写入的两个主题（15 条） |

## 四、改动清单

### 新增文件

| 文件 | 作用 |
|---|---|
| `tests/test_agent_variants.py` | 5 条：搜索版不许有"记忆够就别搜"的出口、必须要求搜索、必须说明记忆不足、首搜用原句、黑名单非空（防第一条测试形同虚设） |
| `tests/test_eval_memory_high_exemption.py` | 4 条：记忆版豁免来源断言、非记忆版仍需来源、**门控与断言两处规则一致**、默认从严（忘了传参数时不默默豁免） |

### 修改文件

| 文件 | 改了什么 |
|---|---|
| `src/starforge/eval/judge.py` | `evaluate_content` 新增 `memory_high: bool = False` 形参；`must_have_sources` 分支加 memory_high 豁免（记通过 check 并注明"豁免"）；`evaluate_case` 调用处把 `memory_high` 传下去 |
| `src/starforge/agents.py` | ① 新增三个模块常量 `_RESEARCH_SEARCH_NOTE` / `_TEACH_SEARCH_FLOW` / `_CELEB_SEARCH_FLOW`（搜索版文案）与黑名单 `SEARCH_VARIANT_FORBIDDEN`；② 三处内联的 `if enable_search else (...)` 的**搜索分支**替换为常量引用（记忆分支保持内联不动）；③ 搜索版文案去掉"记忆够就别搜"出口，改为"必须先调用 search_web" |
| `src/starforge/eval/run.py` | `summary.json` 新增 `contaminated_by_memory` 字段；有污染时 `logger.warning` 列出题号 |
| `src/starforge/multiagent.py` | supervisor 提示词里 person 那条补一句明确限定："这条只在 person 与 teach 之间取舍……**不是'没有人物就归 teach'**，研究类问题仍是 research"（上一版"没有 → teach"被读成了全局规则，导致 `v2-research-01` 被路由到 teach） |

数据变更（非代码）：删除记忆库里 `火星南极冰下液态水争议`（10 条）与
`木星大红斑新观测`（5 条）—— 我自己实时验证产生的测试数据，总数 178 → 163。

## 五、最终成果

| 项 | 结果 |
|---|---|
| 测试 | 228 → **237** |
| 突变检查 | 加回"记忆够就别搜"出口 → 1 条失败；去掉 memory_high 豁免 → 2 条失败 |
| 产品变化 | 搜索版 agent 不再被允许"凭记忆不搜"（`memory_hits=0` 的题必须真联网） |
| 测评变化 | 记忆污染在 `summary.json` 里可见；`must_have_sources` 不再误伤记忆版回答 |
| 认知变化 | 单次 40 题的数字带方差，已如实记录（见 2.3） |

## 六、未做 / 待办

- **给 40 题测评加 `--repeat N`**：memquality 早就是"每条 3 次取均值"，而端到端测评
  还是单次。这次证明了方差真实存在（同题在两次跑里翻转），加 repeat 是正当的下一步 ——
  代价是时间与额度 ×N。
- **`v2-chat-02` 的产品决策**仍未定（见上一份文档 2.3）。
- **生产环境的 L1/L3 缓存未加时效分级**：它同样会让 agent 认为"记忆已覆盖"而不搜。
- **8000 端口的后端仍在跑旧代码**（它在本次改动之前启动），需要重启才生效。
