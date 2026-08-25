# StarForge 记忆系统

StarForge 是一个基于 FastAPI + LangGraph 的多智能体太空研究平台。本文档介绍其**分层记忆系统**的设计与实现。

## 一、核心架构：L0-L3 语义金字塔

借鉴腾讯 TencentDB Agent Memory 的"语义金字塔"思想，记忆被组织成四级递进结构——越往上越精炼、越贴近用户：

```
┌─────────────────────────────────────────────────┐
│  L3 用户画像    SQLite user_profile 表            │  家乡/兴趣/偏好（精确匹配）
├─────────────────────────────────────────────────┤
│  L2 场景块      Milvus 向量库 (Mem0 管理)         │  研究结论/知识（语义检索）
├─────────────────────────────────────────────────┤
│  L1 原子事实    Mem0 add() 内部 LLM 自动提取      │  把长内容提炼成知识点
├─────────────────────────────────────────────────┤
│  L0 原始对话    LangGraph conversation 字段       │  本次会话上下文
└─────────────────────────────────────────────────┘
```

每轮对话从 L0 产生，逐级沉淀：原始对话 → 事实提取 → 向量存储 → 画像升级。

## 二、存储分工

| 存储 | 放什么 | 生命周期 | 查询方式 |
|---|---|---|---|
| **Milvus**（`starforge_memory` collection） | L2 记忆：向量 + metadata(topic/sources/data/created_at) | 跨会话永久 | 语义相似度（Mem0 管理） |
| **SQLite**（`starforge_memory.db` → `user_profile` 表） | L3 画像：key/value | 永久 | 精确查表 |
| **内存**（LangGraph InMemorySaver） | L0 对话历史 `conversation` | 本次会话（重启丢失） | checkpointer 按 thread_id |

**核心分工**：知识靠"语义找"（Milvus 向量），画像靠"精确记"（SQLite 表），对话靠"临时存"（内存）。

## 三、记忆写入流程（L1 提取 + L2 存储）

以研究员研究"太阳系氧气分布"为例：

```
AI 回答（几百字的研究结论）
   │
   ▼ ① save_research() 调 split_text 切分
   长内容按 500 字符切块（不够 500 字 = 1 块）
   │
   ▼ ② 每块调 mem.add(text, user_id, metadata={topic, sources})
   │
   ▼ ③ Mem0 infer=True：LLM 事实提取
   LLM 读这一块，按知识点提炼成多条独立原子事实
   │
   ▼ ④ 存进 Milvus
   每条独立 hash、独立 id、同 topic
```

**关键点**：
- **切分（split_text）**：我们做的，按固定 500 字符硬切，用于控制 embedding 粒度
- **提取（Mem0 infer）**：Mem0 做的，LLM 按语义把一块内容拆成多条知识点
- 最终 Milvus 条数 = 切分块数 × 每块提取的事实数
- **提取失败兜底**：LLM 偶发返回空 `memory`（认为没有值得提取的事实）时，`add()` 静默不写入 → `save_research` 检测 `results` 为空，改用 `infer=False` 直接存原文，保证记忆不丢（详见"踩坑记录"）

### 记忆后处理节点

所有专家回答后都走 `memory_postprocess_node`，LLM 判断如何处理：

```
memory_postprocess（判断 skip/new/update）
   │ 同时提取用户画像（L3）
   ▼
profile_updater（画像写 SQLite）
   │
   ▼ route_after_memory_postprocess
   new → memory_creator（Mem0.add 存新记忆）
   update → memory_updater（合并旧+新，强制复用旧 topic）
   skip → 结束
```

## 四、记忆读取流程（检索 + 阈值 + 衰减 + 软删除）

`search_research(query)` 是核心检索函数，三道关卡：

```
Mem0.search() 混合检索（语义 + BM25 + 实体 加性融合）
   │
   ▼ ① 相关度阈值
   score < min_score（默认 0.75）直接丢弃
   │
   ▼ ② 时间衰减
   超过 30 天的记忆：score *= 0.98 ^ (age - 30)
   │
   ▼ ③ 软删除
   超过 30 天默认不返回（include_old=True 才放行）
   │
   ▼ 排序取 top-k
```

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

- 默认 **0.75**：高精度，只召回高度匹配的记忆（如"木星大红斑"0.85、"地心说"0.79）
- **记忆回顾场景**：load_memory 命中为空时降到 **0.65** 重试，避免"问以前的内容却说不记得"
- 中文场景 Mem0 融合分数偏低（相关记忆常在 0.3~0.65），需要召回中等相关记忆时可下调 min_score

### 时间衰减与软删除

- **时间戳**：Mem0 自动在每条 metadata 写入 `created_at`/`updated_at`，无需手动
- **时间衰减**：`score *= 0.98 ^ (age - DECAY_DAYS)`，每天衰减 2%，约 35 天权重减半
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

## 六、记忆管理 API

所有路由前缀 `/api/memory`：

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/count` | 记忆库记录数 |
| GET | `/list` | 列出全部记忆（id/topic/text/sources/created_at） |
| GET | `/topics` | 所有主题 + 条数（供下拉框） |
| GET | `/topic/{topic}` | 指定主题的记忆明细 |
| POST | `/search` | 语义检索 |
| GET | `/profiles` | 用户画像列表 |
| DELETE | `/delete/topic/{topic}` | 按主题删除 |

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
├── memory.py        # 记忆存储/检索/画像（L1-L3 落地）
├── agents.py        # 工具 + 专家 Agent 创建
├── multiagent.py    # LangGraph 节点编排 + stream_answer
├── tools/
│   ├── search.py    # SearchProvider / FallbackProvider
│   └── fetch.py     # fetch_text（网页正文提取）
├── routers/memory.py  # 记忆管理 API
└── schemas/memory.py  # 记忆相关 Pydantic 模型
```

## 九、设计权衡

| 决策 | 原因 |
|---|---|
| Milvus 存向量 + SQLite 存画像 | 向量检索快、画像需精确匹配，各司其职 |
| 用 Mem0 而非手写 | Mem0 成熟稳定（事实提取/混合检索/去重），效果有保障 |
| 相关度阈值 min_score 默认 0.75 | 过滤低质量记忆，避免噪声污染；中文融合分数偏低，可下调（记忆回顾场景用 0.65） |
| 时间衰减 + 软删除 | 旧记忆自动降权/隐藏，除非用户显式回溯 |
| 10 轮摘要 | 控制短期记忆上下文窗口，避免撑爆 |
| 三源搜索 fallback | 单个搜索 API 配额/网络不稳定时自动切换 |

## 十、踩坑记录（2026-08-25）

当天排查"记忆系统坏了"过程中遇到的一系列问题与最终解决办法，按排查顺序记录。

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
