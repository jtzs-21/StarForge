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
Mem0.search() 按向量相似度取 top-N 候选
   │
   ▼ ① 相关度阈值
   score < 0.75 直接丢弃
   │
   ▼ ② 时间衰减
   超过 30 天的记忆：score *= 0.98 ^ (age - 30)
   │
   ▼ ③ 软删除
   超过 30 天默认不返回（include_old=True 才放行）
   │
   ▼ 排序取 top-k
```

### 时间衰减与软删除

- **时间戳**：Mem0 自动在每条 metadata 写入 `created_at`/`updated_at`，无需手动
- **时间衰减**：`score *= 0.98 ^ (age - DECAY_DAYS)`，每天衰减 2%，约 35 天权重减半
- **软删除**：超过 30 天默认不参与检索（`include_old=False`），不是物理删除
- **显式回溯**：用户问"去年/以前/很久"时，`researcher_node` 检测关键词设置 `include_old=True`，放行旧记忆

```python
# researcher_node 中
_asks_old = any(w in state["request"] for w in ("去年", "以前", "之前", "很久", "上次", "历史"))
memories = search_research(state["request"], include_old=_asks_old)
```

## 五、短期记忆：10 轮自动摘要

`conversation` 用 `operator.add` reducer 无限累积。为避免撑爆上下文窗口：

- **触发**：conversation 里"用户："前缀出现 10 次（即 10 轮对话）
- **动作**：`summarize_node` 调 LLM 把历史压缩成摘要，存入 `summary` 字段
- **重置**：用 `Overwrite` 清空 conversation，只保留最近一轮

```
START → summarize → supervisor → 各专家 → ...
         ↑ 检查轮数，≥10 触发摘要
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
| 相关度阈值 0.75 | 过滤低质量记忆，避免噪声污染回答 |
| 时间衰减 + 软删除 | 旧记忆自动降权/隐藏，除非用户显式回溯 |
| 10 轮摘要 | 控制短期记忆上下文窗口，避免撑爆 |
| 三源搜索 fallback | 单个搜索 API 配额/网络不稳定时自动切换 |
