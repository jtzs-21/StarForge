# 阶段 12：记忆的写入与检索换回 mem0

> 用户指令：「说实话，我们直接用 mem0 吧，不搞这么麻烦了，之前我们只语义召回还是挺不错的」
> 前一句是决策，后一句是**记忆偏差** —— 见第四节。

## 一、先做的事：把可行性验证到"实测过"再动手

上次剥离 mem0（`43da9e7`，2026-09-11）记了三条坑。换回去之前逐条复核，
**结论是三条里有一条已经不成立、两条仍然成立但各有对策**：

| 旧结论 | 2026-09-12 复核 |
|---|---|
| 提取提示词硬编码、穷举偏向 | **仍成立**。对策：`add(prompt=...)` 进 `## Custom Instructions` |
| `lemmatize_for_bm25` 用英文 spaCy 破坏中文 | **仍成立，而且今天复现了**（见第三节） |
| `Memory.search()` 的 `limit=` 被 `**kwargs` 吞掉 | **仍成立**，v2 参数名是 `top_k` |

另外两条**从源码读出**、决定方案规模的事实：

1. mem0 的 Milvus schema 与我们的集合**字段名完全一致**
   （`id`/`vectors`/`metadata`/`text`/`sparse`，`milvus.py:92-100`），
   且 `milvus.py:84` 的 `_has_bm25_schema` 检查会通过
   → **它直接复用现有集合，196 条不迁移、不重算 embedding**。
   附带的意外收益：我们集合的 `text` 带**中文 analyzer**，
   而 mem0 自建集合**不带**（`milvus.py:97` 没有 `analyzer_params`）
   —— 复用我们的集合，BM25 分词质量反而比它自己建的好。
2. mem0 从 `metadata["data"]` 读正文（`milvus.py:141,305`），
   而我们自建的那批记忆没有这个键 → **不回填就会被读成空串**，
   且 `main.py:1702` 的 `if not payload.get("data"): continue` 会让它们
   **对 mem0 完全隐形且不报错**。

## 二、改动：只换两个函数，`store.py` 保留

方案规模比预想小得多：`store.py` 在生产代码里的消费方**只有 `memory.py`**，
而管理类查询不需要 mem0。所以：

| 操作 | 换之前 | 换之后 |
|---|---|---|
| 写入 | `extraction.extract_memories` + `save_research` 逐条插 Milvus | **mem0 `add(infer=True)`** |
| 检索 | `store.search_dense` + `search_sparse` 手写 RRF | **mem0 `search()`**（它内部融合） |
| 列表/主题/计数/删除 | `store.*` | **不变** |
| SQLite 三表（画像/工作记忆/主题来源） | — | **不变**（mem0 无对应物） |

因为读路径的形状没动，**前端、`schemas/memory.py`、`routers/memory.py` 全部不用改**。

删掉的：`extraction.py` 整个模块（提炼交给 mem0）；`RESCUE_BY_KEYWORD`、
`_user_filter`（本次改动造成的孤儿）。
> ⚠️ `_ensure_collection` **不该出现在这个名单里** —— 我当初把它当孤儿删了，
> 而它是 `store.create_collection` 唯一的调用方。那条链是：**mem0 自建集合时
> 不给 `analyzer_params`**（`mem0/vector_stores/milvus.py:97`）→ 中文不切词
> → **BM25 恒为 0**；而 `analyzer_params` 建完之后**改不了**，只能 drop 重建。
> 删掉它 = 全新部署上中文 BM25 静默失效。**已写回**，并从 `save_research`
> （每次写入）挪到 `_get_memory()`（每次构造实例）—— 换回 mem0 后写入不再
> 经过我们，那是唯一同时覆盖写入与检索的入口。
`harvest_sources` 与来源抽取无关，搬到 `textutil.py`（两个消费方都还在）。

> ### ⚠️ 更正：这里原本写"新增 `memory.replace_topic()`"，那个函数已删除
>
> 第一版我把它当成"更新路径的正确做法"加了上去 —— 写新的、再按 id 删旧的。
> **那是错的**：它还原的是"剥离 mem0 那段时期"的做法，不是 mem0 时代的做法。
>
> mem0 时代更新记忆**不删任何东西**：`memory_save` 工具本体只有
> `save_research(topic, content)`（`43da9e7^:tools/memory_tools.py`），
> updater agent 的提示词虽然说"覆盖存入"，机制上只是**用同一个 topic 再 add 一次**
> —— "更新"靠 mem0 自己的两层实现（Phase 1 向量检索取已有记忆喂给提炼 LLM +
> 写入前 md5 逐字去重）。`delete_research(topic)` 是 `43da9e7` 剥离 mem0 那次
> 才引进的，因为那时没有去重层，只能先删后写。
>
> 现在 `_memory_updater_worker` 直接 `_write_items`，不删任何东西。
> 新增测试盯住三条删除路径全都不被调用。

> ### ⚠️ 更正：`save_research` 第一版丢了三道保险，已取回
>
> 我第一版只搬了主调用，丢了原版的三道：**3 次重试**、**「add 返回空则用
> `infer=False` 补存原文」**（原注释写着"保证记忆不丢"）、**`flush`**。
> 还把 `split_text` 切分改成了整段直传。用户质问"怎么能只取一半"后逐条取回。
>
> **取回原则**：`_get_memory` 与 `split_text` 现在与原版**逐字相同**；
> `save_research` / `search_research` 只剩两类差异 ——
> ① 后续用户明确要求的功能（主题级来源、返回实写条数、缓存键含 user_id），
> ② 原版本身失效的写法（`top_k=` 替代被 `**kwargs` 吞掉的 `limit=`）。

## 三、冒烟跑出来的两个真问题（都是实跑才现形的）

### 1. 中文被英文词形还原截断（旧账复发）

第一次冒烟读回的条目里有这种东西：

```
[2] 观测木星前需让眼睛适应黑暗约 20      ← 后半句没了
[4] 10                                    ← 两字残片
```

根因复现：`lemmatize_for_bm25` 用**英文** spaCy 模型，把中文从**第一个 ASCII
边界**截断，而 mem0 写入时用 `text_lemmatized or data` 填 `text` 字段
（`milvus.py:141`）—— **非空残片覆盖掉正确正文**。

**它长得像"偶发"**：纯中文句子返回空串、被 `or` 兜回原文（安全），
**只有含数字或英文的才被截断**。

> ⚠️ **我今天在这个问题上错过一次**：早先抽样 6 条纯中文，得出"不复现"，
> 据此差点把 `store.py` 顶部那条记录判成过时。样本里一个数字都没有。
> 换含数字的样本后立刻复现。

修法：`memory.py` 在 import 时把 `mem0.memory.main.lemmatize_for_bm25`
换成恒等函数（**必须打 `mem0.memory.main` 这个名字** —— 它用的是
`from ... import`，打 `mem0.utils.lemmatization` 没用）。
`tests/test_mem0_compat.py` 守着这个补丁：mem0 换了导入方式时它红，
而不是让中文在界面上静默截断。

修后同样两条：

```
[5] 观测前应让眼睛适应黑暗约 20 分钟，中途尽量别开白光灯；需要照明时请用红光手电，
    因为白光会瞬间破坏暗适应，且需要重新适应。
[2] 木卫一会从木星表面掠过并投下影子，用 100 倍以上放大可以看到小黑点掠过木星表面。
```

### 2. `_entities` 伴生集合泄漏

mem0 在首次写入时懒建一张 `<集合名>_entities` 实体表。沙箱 teardown 只 drop
`name`，**每跑一轮测评就在库里留一张空表**。已在 teardown 一并 drop。

## 四、纠正用户的一个前提：「之前只语义召回挺不错」

换回 mem0 **不会让召回变好** —— 它用的就是我们那套 DashScope embedding，
本来就是同一批向量。用户觉得"挺不错"的那部分一直没动过。

**长出来的是抽取层**，而那层正是这次要换掉的东西。所以这个决策真正换来的是
"少维护一套自写提炼"，不是"召回变好"。

## 五、验证

- **218 passed**（删 `test_extraction.py` 32 条，新增 `test_mem0_compat.py` 6 条 +
  沙箱重置回归闸 1 条 + 重写若干）
- **新增两条回归闸**（都是静默失败、不报错的那类）：
  - `test_sandbox_resets_mem0_instance_both_ways` —— mem0 实例在构造时固定集合名，
    不重置的话沙箱写入会落到**生产集合**（最高危，且不报错）
  - `test_mem0_compat.py` 六条 —— 参数名、补丁对象、`data` 契约
- **真实写入冒烟**（在 `memq_` 沙箱里走完整路径，mem0 真调 LLM + embedding）：
  - 中文占比 86%，**没被翻成英文** ✅
  - 时效词（月照/过中天/高度角/今晚）**0 命中** ✅
  - 6 条 ≤ 8、总长 50% ≤ 60% ✅
  - 生产集合 196 条 → 196 条，**未被触碰** ✅
- **生产库检索验证**：「木星大红斑的风速是多少」→ 5 条，首条语义分 0.794；
  「如何做红烧肉」→ **0 条**（阈值挡住）。mem0 裸调时后者会返回 0.372/0.255。

**阈值不用重标定**：COSINE 度量下 mem0 的 score 就是原始余弦
（`milvus.py:195-198`，只有 L2 才做 `1/(1+d)` 转换），
`score_details.semantic_score` 与我们原先算的是同一个量，`min_score=0.75` 直接沿用。
`search(threshold=0.0)` 让 mem0 别按它默认的 0.1 抢先过滤，阈值判断只留一处。

## 六、风险与诚实声明

1. **语言不保证**。`Memory.add()` 没接线 `use_input_language`
   （`main.py:948` 调用时没传），只能靠 `prompt=`。实测：带 prompt 时中文
   （探针 4/4 + 冒烟 86%），不带 prompt 时**出过 5/5 全英文**。
   `docs/agent-eval.md:301` 那条"infer=True 稳定输出英文（3/3）"是同一现象。
   **这是本次替换最大的不确定项，而且只有跑测评才看得出来。**
2. **时效过滤靠提示词**，不是代码闸。换之前那三道闸（正则前置、quote 支撑、
   总量）都不在了。冒烟这一次 0 泄漏，但**这是 n=1**。
3. **`data` 回填是一次性、不可逆的写操作**。已备份到
   `D:\starforge_backup\`（196 条含向量，4.4 MB）。
   将来若有写入路径绕过 mem0，记得同步补 `data`，否则那些记忆对 mem0 隐形。
4. **mem0 每次 `add()` 多做一次向量检索**（Phase 1 取已有记忆做去重）。
   沉淀在后台线程，不影响回答延迟，但多耗 Milvus 查询。
5. **我这次错过两次判断，都记在这里**：一次是把 lemmatization 的破坏
   误判成"不复现"（样本没数字），一次是假设冒烟里"无命中"是写入可见性延迟
   （实测延迟不存在，那两次无命中是**正确行为** —— 查询与 fixture 内容本就不相关）。

## 七、取回原版之后的实测（2026-09-12 补）

- 真实冒烟（`save_research` 真实路径，memq_ 沙箱）：实写 7 条、中文 80%、
  生产库 196→196 未动、沙箱无残留
- 评分器实测 `observe-jupiter-tonight` = **0.950**，与 v2 基线持平：
  `ephemeral_leak` 0.0 / `language_drift` false / `durable_recall` 1.0 /
  `cap_ok` 1.0 / `compression_ok` 1.0 / `faithfulness_judge` 1.0 /
  `durable_judge` 0.8

**但时效泄漏是随机的。** 同一天另一次冒烟抽出了
"木星位于双鱼座，亮度 -2.6 等，视直径 44.3 角秒" —— `视直径` 正是这个 fixture
定义的时效词之一；而正式跑那次没抽到。**没有代码闸，泄漏就是掷硬币**，
这是换回 mem0 换来的代价，不是取回原版能解决的（原版也没有代码闸）。

## 八、没做的事

- **40 题端到端测评没有跑**（跑过一次被中途叫停，因为当时代码还要改）。
  `CRITERIA_VERSION` 已是 v3，需要先跑一次 v3 基线再比对。
  代价约 1 小时 + 真实额度。
- **`memory_postprocess_node` 的整段门控仍在**（那个"问题里带时效词就整段不沉淀"
  的缺陷）。换 mem0 后跨轮重复由它的 Phase 1 兜住，**症状会减轻，但缺陷本身还在**。
- `_milvus_client()` 没有取回：它和 `store.get_client()` 重复，加了就是死代码
  （`delete_research` 现在的直连版本还带 `_esc` 防引号注入，比原版更严）。
  `multiagent` 里那两个 LLM agent（`memory_creator_agent` / `memory_updater_agent`）
  也没有取回 —— 它们是我们自己的 agent、不是 mem0 机制，剥离时删掉的理由
  （"两层都不可控，实测把中文翻成英文"）至今成立。
