# StarForge 记忆系统

StarForge 是一个基于 FastAPI + LangGraph 的多智能体太空研究平台。本文档介绍其**分层记忆系统**的设计与实现。

## 一、核心架构：L0-L3 语义金字塔

借鉴腾讯 TencentDB Agent Memory 的"语义金字塔"思想，记忆被组织成四级递进结构——越往上越精炼、越贴近用户：

```
┌──────────────────────────────────────────────────────────┐
│  L3 用户画像    SQLite user_profile 表                     │  家乡/兴趣/偏好（精确匹配）
├──────────────────────────────────────────────────────────┤
│  工作记忆       SQLite working_memory 表                   │  当前状态 / 待跟进话题（每轮无条件注入）
├──────────────────────────────────────────────────────────┤
│  L2 场景块      Milvus 向量库（Mem0 读写 / store.py 定 schema）│  研究结论/知识（语义 + BM25 混合检索）
├──────────────────────────────────────────────────────────┤
│  L1 原子事实    Mem0 `add(infer=True)` 提炼                │  把长内容提炼成知识点
├──────────────────────────────────────────────────────────┤
│  L0 原始对话    LangGraph conversation 字段                │  本次会话上下文
└──────────────────────────────────────────────────────────┘
```

每轮对话从 L0 产生，逐级沉淀：原始对话 → 事实提炼 → 向量存储 → 画像升级。

> **2026-09-12 起，写入与检索换回 Mem0**。
> 见 [docs/2026-09-12-stage12-back-to-mem0.md](2026-09-12-stage12-back-to-mem0.md)。
>
> 中间有一段"自建提炼 + 直连 Milvus"的时期（2026-09-11 → 09-12），那是为了修当时
> 三条实测到的坑。换回来时逐条复核：**词形还原那条仍成立且复现了**
> （见第五节），所以打了补丁中和；另外两条各有用 `prompt=` 与 `top_k=` 的对策。
> `store.py` **保留**：集合 schema 与列表/主题/删除仍归它，mem0 复用同一个集合。
> 原先那套 `extraction.py`（规则前置 + quote 校验 + 三道闸）已删除。

## 二、存储分工

| 存储 | 放什么 | 生命周期 | 查询方式 |
|---|---|---|---|
| **Milvus**（`starforge_memory` collection） | L2 记忆：稠密向量 + 中文 BM25 稀疏向量 + metadata(topic/created_at/user_id) | 跨会话永久 | 语义 + BM25 双路 RRF 融合 |
| **SQLite**（`starforge_memory.db` → `user_profile` 表） | L3 画像：key/value | 永久 | 精确查表 |
| **SQLite**（`starforge_memory.db` → `working_memory` 表） | 跨会话工作记忆：summary + open_topics | 永久 | 按身份取一行 |
| **SQLite**（`starforge_memory.db` → `topic_sources` 表） | **主题级来源 URL**（一个主题一份，见下节） | 永久 | 按 (scope, topic) 取一行 |
| **Redis**（checkpointer） | L0 对话历史 `conversation` | 跨重启 | checkpointer 按 thread_id |

**核心分工**：知识靠"混合检索找"（Milvus），画像与工作状态靠"精确记"（SQLite），对话靠"按会话存"（Redis）。

**长期记忆 vs 工作记忆**（易混，单列）：

| | 长期记忆（L2） | 工作记忆 |
|---|---|---|
| 内容 | 具体事实、研究结论 | 当前状态摘要、未聊完的话题 |
| 取用 | **按相关性检索**，可能检索不到 | **每轮无条件注入**，不依赖检索 |
| 补什么洞 | 用户问过的知识不用重查 | 换了会话仍知道刚才在聊什么 |

## 三、记忆写入流程（L1 提取 + L2 存储）

以研究员研究"太阳系氧气分布"为例：

```
AI 回答（几百字的研究结论）
   │
   ▼ ① Mem0 `add(answer, infer=True)` —— 它自己提炼
   它内部：取该用户已有记忆（向量检索 top_k=10，喂给模型做去重参考）
     → 一次 LLM 提炼（system = ADDITIVE_EXTRACTION_PROMPT）
     → md5 去重 → 批量 embedding → 写入
   我们额外传 `prompt=_EXTRACT_INSTRUCTIONS`（中文 / 丢时效与叙述 /
     绝不泛化 / 保留限定词 / 不写来源）—— 它是**唯一的规则入口**，
     因为没有代码闸了（原先那三道正则/quote/总量闸随 extraction.py 一起删除）
   │
   ▼ ② save_research 收尾
   来源写进 topic_sources 表（**主题级一份**），不再逐条挂（见下节）
   → invalidate_qa_for_topic 失效该主题的问答缓存
```

**关键点**：
- **提炼交给 mem0**：好处是它有"已有记忆去重"这一相（我们自建的那套没有，
  所以同一主题每轮重问一次就多存一份）
- **没有代码闸了**：时效拦截、防编造（quote 支撑）、总量上限全靠提示词。
  **冒烟实测（n=1）时效泄漏 0 条、中文占比 86%**，但这不是代码保证
- **没有值得记的就一条都不写**：`add()` 返回 0 条是**正常结果**（闲聊、纯时效的观测计划等），不是失败
- **写入必须是 mem0 写的**：它从 `metadata["data"]` 读正文，绕过它的写入路径
  会让那条记忆对 mem0 **完全隐形且不报错**（见
  [阶段 12 文档](2026-09-12-stage12-back-to-mem0.md) 第一节）

### 来源是**主题级**的，不是每条记忆一份

一条记忆下面挂一串来源 URL，看起来天经地义 —— 但那份对应关系是假的。

来源来自 `harvest_sources(answer)`，取的是**整段回答**的 URL 列表。原先 `save_research`
在分块循环体内把它写进每条 `metadata`，于是同一个主题下 5 条事实各挂同一份 9 条 URL：
实测 192 条记忆、310 个挂载槽位，去重后只有 57 个真实 URL —— **81.6% 是重复**。
而回答里绝大多数行标的都是「搜索结果」「APOD」这种**名字**，
事实与 URL 的对应关系本来就还原不出来。**每条挂一份等于假装知道，其实不知道。**

参考 mem0 的抽取输出（`mem0/configs/prompts.py:918-944`）：

```json
{"id": "0", "text": "...", "attributed_to": "user", "linked_memory_ids": [...]}
```

**它压根没有 sources 字段** —— 来源是"这一轮查了什么"，不是"这条事实出自哪一篇"。
所以改成主题级：

| | 改前 | 改后 |
|---|---|---|
| 存哪 | 每条记忆的 `metadata.sources` | `topic_sources` 表（`scope`+`topic` 主键） |
| 界面 | 每条下面重复渲染同一份 | 主题头渲染一次 |
| 空来源 | 覆盖成 `[]` | 不写（保留上一轮的，由 `sources_stale` 标注） |

**三处细节不是随手加的**：

- **`scope` 列**：`memquality.sandbox()` 只换 `memory.COLLECTION`，而这张表没有集合维度
  —— 不隔离的话，评测 fixture 的主题（黑洞事件视界、卡尔·萨根…）会以 fixture 的 URL
  留在生产库里，而它们恰恰是真人会问的话题。沙箱 teardown 按 scope 整片删，
  并断言自己那个作用域已经干净。
- **`sources_stale`**：`_memory_creator_worker` 是**追加**语义（不像 updater 会先
  `delete_research`），所以一个主题的来源可能属于上一批事实。这时如实标成「历史来源」，
  而不是假装它覆盖了全部条目。
- **读时回退**：新表里没有该主题时（历史数据），在**已经取到的那把 rows** 上取
  `created_at` 最新一行的列表。不回退的话，现有 70 条有来源的记忆会在界面上凭空消失
  —— 用户报的"来源冗余"会变成"来源没了"，那是更糟的回归。取最新一行而不是并集：
  并集会把不同世代的来源混成一坨。

写入顺序也有讲究：**Milvus → 来源 → 缓存失效**。放在 Milvus 之前，来源写失败会连
整次记忆沉淀一起丢掉；放在失效之后，记忆写进去了缓存却没失效，旧 QA 答案会继续命中
（那条 TTL 是 7 天）。来源只是展示信息，写失败单独吞异常。

### ~~为什么 quote 校验是三级判定~~（2026-09-12 已随 extraction.py 删除）

自建提炼器曾要求模型给出「支撑这句话的原文片段」，片段在原文里找不到依据就丢弃该条 ——
这是一道**代码级**的防编造闸，不需要额外 LLM 调用。判定分三级：
`精确子串 → 归一化（去空白标点）后子串 → bigram 包含度 ≥0.9`。

只用第一级会出问题：原文「观测前让眼睛适应黑暗约 **20** 分钟」（有空格）与模型写的「约20分钟」
会让精确子串失败，**几乎所有好条目被误判成编造**——实测因此丢掉 0.128 分。

> **这道闸现在没有了。** 换回 mem0 后防编造只剩它提示词里的 `No Fabrication` 那一句
> （`configs/prompts.py:679`），没有代码验证。
> 这段保留下来是为了说明"为什么当初那样做"，也是**换回 mem0 所付出的代价之一** ——
> 阶段 12 文档第五节记了实测的数字。

### 记忆后处理节点

所有专家回答后都走 `memory_postprocess_node`，LLM 判断如何处理：

```
memory_postprocess（判断 skip/new/update，并产出 topic）
   │ 同时提取用户画像（L3）
   ▼
profile_updater（画像写 SQLite；**并触发跨会话工作记忆的后台更新**）
   │
   ▼ route_after_memory_postprocess
   new → memory_creator（后台线程：save_research，提炼在 mem0 内部）
   update → memory_updater（后台线程：replace_topic —— 写进去了才按 id 删旧的）
   skip → 结束
```

**注意 `update` 的顺序**：先提炼，**成功才**删旧主题。反过来写会在提炼为空时白丢数据——
而"提炼为空"是正常结果。代码里有注释和回归测试锁住这一点。

## 四、记忆读取流程（检索 + 阈值 + 衰减 + 软删除）

`search_research(query)` 是核心检索函数，三道关卡：

```
store.search_dense()   语义检索 → 原始余弦
store.search_sparse()  BM25 全文检索 → BM25 得分（量级 3~12）
   │
   ▼ ① RRF 融合（k=60）
   score = Σ 1/(60 + rank + 1)     ← 按**排名**融合，不看分数量纲
   │
   ▼ ② 相关度阈值
   entity.semantic_score（原始余弦）< min_score（默认 0.75）丢弃
   │
   ▼ ③ 时间衰减
   超过 30 天的记忆：score 与 semantic_score 同乘 0.98 ^ (age - 30)
   │
   ▼ ④ 软删除
   超过 30 天默认不返回（include_old=True 才放行）
   │
   ▼ 排序取 top-k
```

**为什么用 RRF 而不是加权求和**：两路分数量纲完全不同（余弦 0~1，中文 BM25 可达 10+），
加权必须先归一化——而归一化正是旧实现翻车的地方（mem0 的融合分对中文标定错误，
相关记忆被压到 0.4~0.5，与不相关的 0.29~0.35 难以区分）。RRF 只看排名，绕开这个问题。

**两个分数语义不同，不能混用**：
- `entity.semantic_score` = **原始余弦**，`load_memory_node` 用 `>= 0.7` 判断 `memory_high`
- `score` = RRF 融合值（约 1/61 起），**只用于排序**

**降级**：BM25 分支异常时退化为纯语义检索——绝不退化为零召回。

### 统一记忆加载（load_memory 节点）

`load_memory` 节点在 supervisor **之前**统一检索记忆，结果注入共享字段 `memory_text / old_memory / old_topic`，全图专家节点共享。这样路由到哪个专家都有记忆，不会"分到不查记忆的节点就失忆"：

```python
# load_memory_node 中
_asks_old = any(w in request for w in ("去年", "以前", "之前", "很久", "上次", "历史"))
memories = search_research(request, include_old=_asks_old)
# 记忆回顾型问题（"我之前有问过X吗"）整句相似度低，命中为空时降阈值重试
if not memories and any(w in request for w in ("问过", "记得", "回忆", "以前", "之前", "有没", "是否")):
    memories = search_research(request, min_score=0.65, include_old=True)
```

### 阈值 min_score

- 默认 **0.75**，作用在**原始余弦**上：高精度，只召回高度匹配的记忆
- **记忆回顾场景**：`load_memory_node` 命中为空时用 `include_old=True` 重试，放行旧记忆
- 阈值**没有**因为引入 BM25 而放宽。代码里留了一个 `RESCUE_BY_KEYWORD` 开关
  （BM25 前 3 命中即使余弦不达标也放行），**默认关闭**：实测「今晚能看到什么」
  会把一条黑洞记忆捞进来（BM25 命中的是"看到"这个常用词），而这条查询的正确答案
  其实是"没有相关记忆"。要打开必须先有量化对比数据。

### 时间衰减与软删除

- **时间戳**：写入时由 `save_research` 写进 `metadata.created_at`（不再依赖第三方库自动写）
- **时间衰减**：`score *= 0.98 ^ (age - DECAY_DAYS)`，每天衰减 2%，约 35 天权重减半。
  **同时作用于 `score` 与 `semantic_score`**，保证排序与过滤口径一致
- **软删除**：超过 30 天默认不参与检索（`include_old=False`），不是物理删除
- **显式回溯**：用户问"去年/以前/很久"时，`load_memory_node` 检测关键词设置 `include_old=True`，放行旧记忆

## 五、短期记忆：10 轮自动摘要

`conversation` 用 `operator.add` reducer 无限累积。为避免撑爆上下文窗口：

- **触发**：conversation 里"用户："前缀出现 10 次（即 10 轮对话）
- **动作**：`summarize_node` 调 LLM 把历史压缩成摘要，存入 `summary` 字段
- **重置**：用 `Overwrite` 清空 conversation，只保留最近一轮

```
START → summarize → load_memory → supervisor → 各专家 → ...
         ↑ 检查轮数，≥10 触发摘要   ↑ 统一检索记忆注入共享字段
```

`_history_text` 注入时读 `summary + conversation`（摘要 + 最近对话）。

### 跨会话工作记忆（补"换会话就断片"的洞）

上面的 `summary` 是**按会话**的，活在 thread checkpointer 里。会话 A 聊完木星大红斑，
用户在会话 B 问「那它会消失吗」——原句里没有"木星"，语义检索必然命不中，B 完全不知道在说什么。

工作记忆（SQLite `working_memory` 表）解决这个：存 `summary` + `open_topics`，
**每轮无条件注入**，不依赖检索命中。

- **写**：`profile_updater_node`（每轮末尾，后台线程）调 LLM 合并；失败退化为规则更新
  （规则版只由已有记忆 + 本轮文本拼装，不可能编造）
- **读**：`load_memory_node` 注入到 `memory_text`
- **重置**：`DELETE /api/memory/working-memory`（删会话**不会**清它——两者作用域不同）

> **为什么每轮都注**（2026-09-12 定案）：`_history_text` 注入的 `summary + conversation`
> 是**按会话**的（活在 thread checkpoint 里），工作记忆是**按用户**的。两者看似重复，
> 但会话切换后 checkpoint 为空而工作记忆有内容 —— 这正是它存在的理由。
>
> 当天曾一度收紧成"只首轮注入"（理由是"第二轮起与 _history_text 重复"），
> **同一天按 giftia 的做法撤回**：giftia 的 `working_memory.py:7` 写明"始终注入
> system prompt"，`emotion_graph.py:446` 每轮调 `format_for_prompt`。
> 每轮都注的代价是 prompt 里多一段；不定期的代价是"这一轮模型又不记得用户了"，
> 后者更难发现。**别再以"重复"为由收紧它**。

三个必须遵守的约束（都有回归测试）：

1. **只注入 `memory_text`，不碰 `memory_hits` / `memory_high`** —— 后者由 Milvus 命中派生，
   混进去会把 `memory_high` 抬成 True，让专家走"无搜索 agent"——等于用一句摘要骗系统说
   "记忆已覆盖"，从此不再联网。
2. **在 `qa_set` 之后注入** —— 否则工作记忆会被烤进 7 天 TTL 的 Redis 缓存，
   用户会一直看到上周的上下文。
3. **放在 `profile_updater_node` 而不是 `summarize_node`** —— 后者在图开头跑，
   那时 `state.answer` 还是上一轮的残留；用户答完就切会话的话这一轮永远进不去，
   而"切会话能接上"恰恰是它要解决的事。

## 六、记忆管理 API

所有路由前缀 `/api/memory`：

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/count` | 记忆库记录数 |
| GET | `/list` | 列出全部记忆（id/topic/text/created_at） |
| GET | `/topics` | 所有主题 + 条数（供下拉框） |
| GET | `/topic/{topic}` | 指定主题的记忆明细 + 该主题的 sources |
| POST | `/search` | 语义检索 |
| GET | `/profiles` | 用户画像列表 |
| DELETE | `/delete/topic/{topic}` | 按主题删除 |
| GET | `/working-memory` | 跨会话工作记忆（summary + open_topics） |
| DELETE | `/working-memory` | 清空工作记忆 |

前端消费这些端点的是记忆库弹层（`web/src/components/MemoryModal.vue`）——
在这之前它们**调用 0 处**，是死代码。

## 七、搜索工具：三源 fallback 链

研究员搜索用 `search_web` 工具，内部按顺序尝试多个搜索 API，配额不足自动切换：

```
FallbackProvider([
    FirecrawlProvider,   # 优先
    TavilyProvider,      # 兜底
    BochaProvider,       # 国内直连，网络最稳
])
```

摘要不够时，`fetch_web_page` 工具抓取原文全文补充（基于 trafilatura 正文提取）。

## 八、文件结构

```
src/starforge/
├── store.py           # Milvus 直连：集合 schema（中文 analyzer/BM25）+ 管理查询
├── memory.py          # 记忆对外 API：Mem0 写入/检索 + 画像 + 工作记忆 + 衰减
├── textutil.py        # 生产与评测共用的文本工具（JSON 容错解析 / bigram / 来源抽取）★
├── agents.py          # 工具 + 专家 Agent 创建
├── multiagent.py      # LangGraph 节点编排 + stream_answer
├── tools/
│   ├── search.py      # SearchProvider / FallbackProvider
│   └── fetch.py       # fetch_text（网页正文提取）
├── routers/memory.py  # 记忆管理 API
├── schemas/memory.py  # 记忆相关 Pydantic 模型
└── eval/
    ├── memquality.py  # 记忆质量度量：fixture/沙箱/评分
    ├── mem_run.py     # 度量 CLI（python -m starforge.eval.mem_run）
    └── datasets/memquality/*.yaml   # 4 条度量 fixture
```

分层职责：`store.py` 只管"怎么跟 Milvus 打交道"（集合 schema + 管理查询），
`memory.py` 是领域逻辑（Mem0 的**写入与检索**、衰减、软删除、缓存、画像、工作记忆）。
提炼本身不归我们了 —— 在 mem0 的 `add(infer=True)` 内部。

## 九、设计权衡

| 决策 | 原因 |
|---|---|
| Milvus 存向量 + SQLite 存画像/工作记忆 | 向量检索快、结构化状态需精确匹配，各司其职 |
| **不用 Mem0，自建提炼 + 直连 Milvus** | 见下方"为什么反过来" |
| 相关度阈值 min_score 默认 0.75（作用在原始余弦） | 过滤低质量记忆，避免噪声污染 |
| 阈值不因引入 BM25 而放宽 | 关键词救援有明确假阳性（见四节末尾），未经量化不启用 |
| 时间衰减 + 软删除 | 旧记忆自动降权/隐藏，除非用户显式回溯 |
| 10 轮摘要 + 跨会话工作记忆 | 前者控制单会话上下文窗口，后者解决换会话就断片 |
| 三源搜索 fallback | 单个搜索 API 配额/网络不稳定时自动切换 |

**为什么反过来（2026-09-11 的结论）**：原表格写的是"用 Mem0 而非手写，因为它成熟稳定"。
实测推翻了这个判断——它的三处行为对我们是净损害：

1. **提取提示词硬编码**在 `_add_to_vector_store` 里（"每条可记忆信息都必须捕获"），
   调用方传的 `prompt=` 只进 user prompt，压不过它。结果是中文被翻成英文
   （度量里 4/12 次）、"今晚21:40"这类时效数据被当知识存。
2. **`lemmatize_for_bm25` 用英文 spaCy 处理中文，且在写入和查询两侧都跑**。
   实测 142 条记忆里 46 条 `text` 被破坏（"卡尔·萨根"41 字传记被还原成 "day"）、
   96 条被清空、**完好 0 条**。BM25 对我们的数据 100% 失效。
3. **`Memory.search()` 的 `limit=` 被 `**kwargs` 静默吞掉**，"超量召回"那行代码从未生效。

"成熟稳定"是对英文场景而言的。中文 + 我们这种内容类型下，它的默认行为是错的，
而**默认行为改不动**——这才是决定自建的根本原因。

## 十、踩坑记录（2026-08-25）

当天排查"记忆系统坏了"过程中遇到的一系列问题与最终解决办法，按排查顺序记录。

> ⚠️ **本节是历史记录**（2026-08-25，当时仍在用 Mem0）。里面提到的
> `Mem0.search()` 融合行为、`infer=True` 空返回等，都是**当时**的现象；
> 2026-09-11 剥离 Mem0 后这些代码路径已不存在。保留它是为了记住
> "为什么当时会那么判"，以及哪些坑是换了实现之后才真正消失的。

### 1. 问以前的内容却不记得

**现象**：问"我之前有问过地心说的内容吗"，助手回答"没有"。但记忆库里明明有地心说（检索 score 0.79）。

**根因（两个叠加）**：
- **路由**：supervisor 把"记忆回顾"类问题分到了 `chat` 节点，而 chat 节点原本不查长期记忆，只能凭印象回答。
- **检索**：完整问句"我之前有问过地心说的内容吗"做 embedding 后，语义重心被"问过/内容吗"等口语词稀释，与记忆文本相似度降到 0.72，被 0.75 阈值挡在门外——**记忆在，是没捞上来**。

**解决**：
- 新增 `load_memory` 节点在 supervisor 之前**统一检索记忆**，注入共享字段 `memory_text/old_memory/old_topic`，六个专家节点全部改读共享字段，不再各自重复检索。这样路由到哪个专家都有记忆。
- `load_memory` 检测到记忆回顾意图（"问过/记得/回忆"等）且命中为空时，**降阈值到 0.65 重试**一次。

### 2. 记忆存不进去（写入丢失）

**现象**：`save_research` 执行无异常，但 `memory_count()` 不增加，检索也查不到。

**根因**：Mem0 默认 `infer=True` 依赖 **LLM 事实提取**。DeepSeek 偶发返回空 `memory` 数组（认为"没有值得提取的事实"），`add()` 静默不写入、返回 `{"results": []}`，没有任何报错。实测同一内容连测 8 次，0 次空——但无意义文本（如"这是测试记忆内容"）会被 LLM 合理判断为空。**LLM 提取不稳定是"存不进"的根因**。

**解决**：`save_research` 改为 `infer=True` + 兜底：
```python
result = mem.add(text, user_id=USER_ID, metadata={...})   # 默认 infer=True 提取
if not (result or {}).get("results"):                       # 提取为空时
    mem.add(text, user_id=USER_ID, metadata={...}, infer=False)  # 直接存原文
```
LLM 提取失败不阻塞存储，记忆不丢。

### 3. 搜不到新记忆（检索阈值）

**现象**：记忆实际存进去了（`/count`、`/topics`、`/list` 都能看到），但搜索框搜不到。

**根因**：两个关键认知错误：
- 曾误判"Mem0 的 `Memory.search()` 只走语义向量，BM25 关键词是独立的 `keyword_search` 没被调用"——**实际 v3 的 `Memory.search()` 内部已做混合融合**（`score_and_rank`：语义 + BM25 sigmoid 归一化 + 实体，加性除以信号数），并非只走语义。
- 融合公式 `final = (semantic + bm25 + entity) / max_possible`（有 BM25 时 ÷2）**天然压低分数**：语义 0.63 + BM25 0.34 → 融合后只有 0.485。中文相关记忆融合分普遍落在 **0.3~0.65**，原 0.75 阈值把相关记忆几乎全滤掉。

**解决**：`search_research` 增加 `min_score` 参数（默认 0.75，高精度），记忆回顾等场景可下调（load_memory 用 0.65 重试）。**用 `explain=True` 看 `score_details`** 能直观看到语义/BM25/实体各自的贡献。

### 4. 记忆里的话被说成"你提到过"（人称错误）

**现象**：记忆内容是**助手当时讲解的知识**，但 agent 回忆时却说"你提到过'地心说是古代天文理论…'"——把助手的话安到了用户头上。

**根因**：记忆库存的是 `state["answer"]`（助手的回答），注入时措辞"以下是**用户问过/记录过**的历史内容"，让 agent 误以为这些是用户的原话。

**解决**：chatbot 注入措辞明确——"以下是此前对话产生的相关内容（注意：是助手当时讲解的知识，并非用户的原话）"，并规定回答句式"你问过 → 我讲过"，禁止写"你提到过"。

### 5. rerank 尝试与回退

**尝试**：按官方文档配置 LLM Reranker（DeepSeek）提升排序精度。

**结果（实测不利，已回退）**：
- **太慢**：每次 search 对候选逐条调 LLM 打分，42 秒/次，不适合每轮对话的 load_memory。
- **排序反而变差**：LLM 主观打分偏好"泛相关"（"霍金研究笔记"因涉及黑洞被高分）而非"精确相关"（黑洞科普被挤掉）。

**结论**：LLM rerank 对短 query 不稳定且太慢，本项目用 Mem0 自带混合检索 + 阈值即可。

### 6. 为什么分数这么低（原理澄清）

**现象**：有的记忆 0.85（木星大红斑），有的只有 0.4~0.5（黑洞、引力波）。

**解释**：分数高低取决于**库里有没有与该 query 高度重合的记忆**：
- 库里存了 11 条木星大红斑，query 与记忆标题几乎逐字重合 → 语义 + BM25 双高 → 0.85。
- 库里没有黑洞专门记忆（黑洞科普被清理），只剩霍金笔记里顺带提到黑洞 → 只能泛相关 → 0.5。

**结论**：不是系统退步，是"数据决定分数"。真实沉淀的记忆（木星 0.85、地心说 0.79）分数一直很高。用 0.75 高阈值时，分数中等但确实相关的记忆（月球 0.65、霍金 0.5）会被过滤，需要时下调 min_score。
