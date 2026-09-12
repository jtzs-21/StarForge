# StarForge

中文太空研究 Agent。用自然语言提问，系统自动判断意图并分派给对应专家，给出一份**带来源**的回答。

```
问：木星大红斑为什么是红的 / 今晚在北京能看到什么 / 查小行星数据
```

## 快速开始

```bash
# 1. 配置（.env.example 有全部模板）
cp .env.example .env
#    至少填 DEEPSEEK_API_KEY；搜索与 embedding 的 key 缺失时功能降级但不报错

# 2. 安装后端依赖
uv sync            # 或 pip install -e .

# 3. 构建前端（首次必须做一次）
cd web && npm install && npm run build && cd ..

# 4. 启动
python main.py
#    打开 http://127.0.0.1:8000/
```

一条命令同时提供前端页面（`GET /`）和 API（`/api/*`），同源，无需额外配置跨域。

### 前端开发模式（改 UI 时用）

构建产物没有热更新。改前端时开两个终端：

```bash
python main.py            # 终端 1：后端 8000
cd web && npm run dev     # 终端 2：Vite 5173，/api 自动代理到 8000
```

然后开 **`http://127.0.0.1:5173/`**（注意是 5173）。改 `.vue`/`.ts`/`.css` 存盘即生效。

## 架构

### 请求流

```
用户提问
   ↓
begin_turn（集中重置"按轮"通道 —— 一处归零，入口不用各记一遍）
   ↓
summarize（≥10 轮时压缩历史）
   ↓
load_memory（统一检索：Redis 问答缓存 → Milvus 混合检索 → 搜索缓存 → 注入工作记忆）
   ↓
supervisor（安全门 + 路由到 7 类之一）
   ↓
专家：research / teach / person / observe / data / chat / refuse
   ↓
evidence_gate（本轮回答有没有外部依据？确定性判定，无 LLM）
   ↓ 有可执行修法且未超上限
replan ──→ 回对应专家重跑（有界，MAX_REPLAN=2）
   ↓ 否则
reviewer（研究/科普/人物经评审：只出建议，不打回）
   ↓
memory_postprocess（判断 skip/new/update + 提取画像；无证据则强制 skip）
   ↓
profile_updater（写画像 + 更新跨会话工作记忆）
   ↓
memory_creator / memory_updater（后台线程沉淀，不阻塞回答）
```

`refuse` 直接到 END（拒绝内容不沉淀记忆）。

**两处编排设计照抄开源实现**（不是自己想的，出处见下面的注释与
[docs/2026-09-12-stage-reference-driven.md](docs/2026-09-12-stage-reference-driven.md)）：

- **`begin_turn` 集中重置**（照 open_deep_research 的 channel 设计）：按轮字段原先靠
  每个入口各手写一遍，漏一个就跨轮残留（评审语串轮、工具轨迹串轮会让门控失效）。
  现在只有这一处需要维护。同源引入 `override_reducer`
  （`{"type":"override","value":…}` 整体覆盖，否则追加）。
- **有界重规划**（照 Astro_Agent 的 reflexion）：失败信号先变成**可执行的修复项**；
  **没有可执行修法就放弃**（基础设施故障重试无意义，不空转到上限）；
  计数与判定写在**节点体内**，条件边只读决策 token
  —— LangGraph 不会可靠持久化路由函数里的状态改动。
  重跑时前端收 `reset` 帧、丢弃上一版正文（照 deer-flow 的"作废重来而非撤回"）。

**证据门控**（`src/starforge/evidence.py`）断开的是一个自我强化环：

```
一次没联网的回答 → 落库 → 下次同类问题高置信命中记忆 →
走"禁用搜索"的记忆版 agent → 又产出无来源内容 → 又落库
```

一次失败会把这个系统永久锁进"这类问题不再联网"的模式。门控本身只做两件确定性的事：
判定 `evidence_ok`，以及**证据不足时不许沉淀**。"要不要重跑"交给 `replan` 节点
（见上面的有界重规划）——两者分开是因为重跑有成本（重新联网 20~30 秒、用户等待翻倍），
必须**有可执行的修法**才值得做。

判定依据是**成功的**工具调用（失败的调用没取到数据，不算依据；见 `tools/contract.py`）
或报告里真实列出的来源。只对 research / observe / data 门控：teach / person 允许讲既有
知识，追究外部来源会把正常行为判成失败。

### 引用核对（`src/starforge/citations.py`）

门控只判断"有没有取过依据"，**引用核对**多问一句"报告里写的 URL 是不是真的来自本轮检索"。
做法照抄两个独立实现（deer-flow 的 `receipt_verification.py` 把引用对回工具执行流水；
Astro_Agent / StarWhisper 用集合差集），三方都是**纯确定性匹配**，不上 embedding、不上 LLM。

两条判定，用词的强弱是刻意区分的（照抄 deer-flow 的措辞纪律：强肯定词留给硬门）：

| 情形 | 处理 |
|---|---|
| 主张有来源、却**本轮一条检索记录都没有** | **硬拦**，不沉淀（这正是那个自我强化环的入口） |
| 检索到了、只是有几条来源对不上本轮结果 | **只报数，不拦** |

第二条为什么不拦：实测（2026-09-12）发现那些 URL **抓取返回 200、是真的**，
只是模型凭既有知识写的。确定性代码区分不了"凭知识写的真来源"和"真编造"，
据此定罪会误伤正确答案 —— 那比漏判更糟。措辞上也用 `resolved` / `unverified`，
**不用 `verified` / `passed`**，因为"能对上出处"不等于"内容正确"。

### 记忆系统

四层，职责不同：

| 层 | 存哪 | 取用方式 |
|---|---|---|
| 工作记忆 | SQLite `working_memory` | **每轮无条件注入**（补"换会话就断片"） |
| 用户画像 | SQLite `user_profile` | 每轮注入 |
| 长期记忆 | Milvus `starforge_memory` | 语义 + 中文 BM25 双路 RRF 融合检索 |
| 会话上下文 | Redis checkpointer | 按 thread_id |

长期记忆的写入是**两段**：`extraction.py` 提炼出 ≤5 条（规则前置 → 保守 LLM → quote 支撑校验），
`store.py` 逐字存原文进 Milvus。**不使用 Mem0**——原因见 [docs/memory-system.md](docs/memory-system.md) 第九节。
写入还要过证据门控（见上），无外部依据的回答不进库。

这套改写有量化验证（`eval/mem_run.py`，4 条 fixture × 3 次取均值）：
**0.663 → 0.915**，四个 fixture 均提升，语言漂移 4/12 → 0/12，平均 recall 0.711 → 0.875。
存档 `eval-runs/baseline-memq2` 与 `eval-runs/after-all`（都是 `mode=real, repeat=3, judge=True`，
条件一致才可比 —— judge 不可用时权重会重新归一）。详见
[docs/2026-09-11-changes.md](docs/2026-09-11-changes.md) 第三节。

### 流式协议

`/api/ask/stream` 推强类型帧，按**生命周期**分而不是措辞分
（[web/src/types.ts](web/src/types.ts) 有各帧的说明）：

| 帧 | 用途 | 生命周期 |
|---|---|---|
| `status` | 临时进度（"正在联网搜索…"） | 正文一到就隐藏 |
| `delta` | 回答正文 | 逐帧累加 |
| `tool_result` | 工具跑完的结果（成功/失败 + 一行摘要） | 临时进度，逐条列出 |
| `notice` | **附在回答末尾的说明**（如"本轮未取得外部来源"） | 随回答持久化，刷新仍在 |
| `reset` | **作废已显示的正文、重新开始**（有界重规划触发了重写） | 清空当前气泡重来 |
| `usage` | 一次模型调用的用量与生成耗时 | 累加进底部状态条 |
| `tool_time` | **一批**工具跑完的总耗时 | 同上 |
| `error` | 异常 | 追加到正文末尾 |

`status` 与 `notice` 必须分开：`status` 只在尚无正文时展示（它说的是"还在等什么"），
而"本轮未取得外部来源"这类说明**总是发生在正文之后**，走 status 会被静默丢掉。

**工具失败要看得见**：`tool_result` 里 `ok=false` 的那条会标出来。原先工具结果被整条丢弃，
于是搜索挂了在界面上完全不可见——用户只看到一个没有来源的回答。

`tool_time` 按**批**报而不是按工具报：一次模型响应会**同时**派发好几个工具
（实测一次研究 10 次工具调用只对应 7 次模型调用）。逐个相加会把并行的几个重复计几遍，
只记第一个又会让多数报 0（第一版就是这样，实测 10 次里 7 次是 0）。
取"这一批从派发到最后一个返回"的墙钟跨度：并行自然只算一次，也正是用户等的那段。

### 底部状态条

界面底部实时显示本会话真实花掉的账：

```
1 轮 · 12 步 · 7 次工具 · 7.4s 首字平均 · 57 tok/s · 6.4K 输入 tok · 2.4K 输出 tok
```

数据全部来自上面的 `usage` / `tool_time` 帧，没有估算。**三类时间口径分开报**
（首字等待 / 模型生成 / 工具执行）—— 它们相加不等于会话时长（检索、路由、排队都在外），
合成一个"总耗时"会很好看，但真慢下来时定位不到是哪一段。悬停每项有口径说明。

前缀缓存命中率**不在这条上展示**（帧里带着这个字段，服务端 `usage_log` 照常记进日志）。
判断是这个数字对使用者没有可操作性 —— 它主要由提示词顺序决定，用户看多少遍也改不动它。

### 界面

太空主题：深空底 + 三层视差星场 + 星云 + 偶发流星（`Starfield.vue`，纯 CSS，
位移量等于平铺周期所以循环无缝、不依赖视口尺寸）；面板是**半透明玻璃**而不是不透明深色
—— 否则星空只剩侧边一条缝，主题白做。

**尊重系统的"减少动态效果"**：`prefers-reduced-motion: reduce` 时星空仍在但不再漂移/闪烁。

> ⚠️ 星空层必须是 `.app-layout` 的**兄弟**，不能放进它里面。放进去的话它是"定位元素 +
> `z-index: 0`"，而侧栏/聊天区是静态元素 —— 同一层叠上下文里定位元素画在静态元素**之上**，
> 整片星空会盖住界面（实测症状：底部状态条框量得到、`elementFromPoint` 也命中它，
> 就是一个像素都不画，而"文字在不在 DOM 里"的断言照样全绿）。
> 冒烟测试里有一条专门钉这个结构。

## 配置

全部经 `.env`（`src/starforge/config.py` 定义）。关键项：

| 变量 | 说明 |
|---|---|
| `DEEPSEEK_API_KEY` | **必填**，缺失启动即报错 |
| `TAVILY_API_KEY` / `FIRECRAWL_API_KEY` / `BOCHA_API_KEY` | 搜索，三源自动 fallback；全缺则只能靠记忆回答 |
| `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` / `EMBEDDING_MODEL` | 向量（阿里 DashScope） |
| `MILVUS_URI` | 默认 `http://localhost:19530` |
| `REDIS_URL` | 缓存与会话持久化；不可用时自动降级 |
| `API_TOKEN` | 留空=不鉴权（本地）；非空则除 `/health` 外需 `Authorization: Bearer <token>` |
| `JUDGE_API_KEY` 等 | 测评用的 LLM-as-judge，独立于被测模型 |

## 测试

三层，各管一件事：

```bash
# 1. 单元测试（离线，秒级）
python -m pytest -q
#    285 个。Milvus 相关用例在服务不可达时自动跳过。

# 2. 端到端测评（40 题，真实调用 agent + 搜索 + judge，约 1 小时）
python -m starforge.eval.run --seed --clean-redis
python -m starforge.eval.run --mock          # 离线验证判定引擎，秒级
#    跑完在 eval-runs/<时间戳>/ 出 report.md 与 summary.json
#    每题增量落盘：跑到一半被 Ctrl-C / 余额耗尽时，已跑完的题还在
#    最近一次基线：40/40，均分 1.00，INVALID 0，记忆污染 0
#    **但要连同这个说明一起读**：评测集今天在两处被更正经过 ——
#      · v2-data-02 的题面补上日期（原先要求一个需要日期才能调用的工具、却不给日期，
#        模型唯一的"通过方式"是编造生日；它实际答的"请告诉我生日"是完全正确的）
#      · v2-chat-02 的期望从 chat 改成 research（它问的是宇宙的事实状态，不是主观看法；
#        而提示词定义 chat 为"与太空无关的普通聊天"—— 原期望与提示词互相矛盾）
#    两处都写了理由、都在 git log 里可复核。判断标准是"哪种路由对用户是对的"，
#    不是分数 —— 若改完分数变低，照样会改。更正前是 36/40，失败中还有 2 个是尺子错。

# 3. 记忆质量度量（跑真实写入路径，给记忆质量打分）
python -m starforge.eval.mem_run             # 默认每条 3 次取均值
python -m starforge.eval.mem_run --mock      # 离线验证打分框架
#    跑在 memq_ 前缀的沙箱集合上，不会碰生产记忆库

# 4. 前端冒烟（需后端起着 + 前端已构建）
cd web && npm run smoke
#    用系统已有的 Edge/Chrome 驱动真实页面，验证渲染、记忆库弹层、
#    以及流式帧的渲染（用带延迟的 fetch mock，不发真请求、不烧模型额度）。
#    截图落在 web/.smoke/。29 项。
#    注意：无头 Chrome 默认报 `prefers-reduced-motion: reduce`，所以截图里
#    星空是静止的 —— 那是降级规则生效，不是动画没写。要截动效自己模拟该偏好。
```

**测评为什么要关掉三个开关**（`eval/runner.py` 里逐条注明了原因）：
记忆沉淀、跨会话工作记忆、L1/L3 语义缓存。前两个是写，第三个是读——
它们都**跨题共享**，会让后面的题吃到前面同主题题的产物，结果就依赖题目顺序、
不可复现。踩过两次坑：工作记忆存在 SQLite（`--clean-redis` 清不到），
语义缓存在这轮**期间**被填进去（`--clean-redis` 也挡不住，它只在开跑前清一次）。

## 目录结构

```
src/starforge/
├── api.py              FastAPI 应用（含前端产物托管）
├── multiagent.py       LangGraph 图：18 个节点 + 路由函数 + 流式事件
├── agents.py           各专家 agent 的构建（模型/工具/中间件/提示词）
├── evidence.py         证据门控：回答有无外部依据（确定性，无 LLM）
├── citations.py        引用核对：回答的 URL 对回本轮检索到的 URL
├── store.py            Milvus 直连：中文 analyzer + BM25 + 混合检索
├── extraction.py       记忆提炼：规则前置 → 保守 LLM → quote 校验
├── astronomy.py        观星计算：Skyfield 定位 + 日落/月照（确定性）
├── memory.py           记忆对外 API：保存/检索/画像/工作记忆/衰减
├── memory_migrate.py   记忆库迁移（备份 → 重建 → 向量搬回）
├── tools/              工具定义（搜索/抓取/NASA/观测/记忆）
│   └── contract.py     工具失败契约：失败时统一返回哨兵
├── middleware/         日志与安全中间件
├── routers/            HTTP 端点
└── eval/               测评与度量

web/                    Vue 3 + TypeScript + Vite 前端
├── src/components/     ConversationList / ChatArea / MessageBubble / ChatInput / MemoryModal
│                       Starfield（星空背景）/ StatsBar（底部实时用量条）
├── src/styles/main.css 设计 token（换主题只改这一处 :root）
├── src/store.ts        响应式会话状态 + 流式收发 + 用量累加
├── src/api.ts          所有请求收口（含手写 SSE 解析）
└── scripts/smoke.mjs   浏览器冒烟测试

docs/                   改动记录、记忆系统、测评说明
```

## 已知限制

- **无成本约束**：不做按用户的预算上限。但**用量可观测** —— 每次模型调用的
  输入/输出 token 随 `usage` 帧推到界面底部的状态条；`usage_log` 中间件另外把
  **前缀缓存命中数**写进日志（`[usage] 输入 901 tok，前缀缓存命中 640（71%）`）。
  实测命中率约 71%，所以"把固定指令移到最前"那条优化
  **按数据不该做**（最多再争 29%，而重构提示词会动模型行为）。
- **状态条的两个口径**（不打算"优化"成更好看的样子）：`gen_ms` 从该次调用的**首块
  token** 算起，不含预填充，所以它不是"用户等了多少"（那段由"首字平均"负责）；
  推理 token 若未计入 `output_tokens`，`tok/s` 会偏保守 —— 没去猜 provider 的计数口径。
  首字等待实测 7.4s（含路由 + 记忆检索 + 语义检索 + 预填充），现在**显式暴露**但未优化。
- **无 HITL**：没有需要人工审批的操作。
- **单用户**：2026-09-11 移除了多用户认证，记忆与画像归属固定身份。
- **`RESCUE_BY_KEYWORD` 默认关闭**：关键词救援有明确假阳性，未经量化验证不启用。
- **观测类回答多不沉淀**：观星指南结构上以时效数据为主，提炼阶段多被判为"不值得长期记住"。
  这与 30 天软删除的既有行为一致，但它是一个可见的行为差异。
- **重规划最多 2 次**，且只有 research / observe / data 三条门控路由会触发；
  失败原因是基础设施故障（搜索 key 缺失、provider 全挂）时**不重试** —— 重试也是同样结果。
  代价是用户可能多等一轮（重新联网 20~30 秒）。
- **`v2-chat-02` 的期望已于 2026-09-12 更正**（`chat` → `research`）：它问的是宇宙的
  **事实状态**（费米悖论），不是助手的主观看法；而提示词把 chat 定义为"与太空无关的
  普通聊天"，原期望与提示词互相矛盾。改的是**题**不是提示词 ——"零工具主观闲聊"的
  覆盖面由 `v2-chat-01`（"你相信有外星人吗？"）保留着。详见阶段文档。
- **L1/L3 语义缓存是跨题共享的**：生产环境（同一用户 1 小时内问相关话题）这是想要的，
  但它会让 agent 认为"记忆已覆盖"从而跳过联网。测评已隔离，生产未加时效分级。
- **评测集只有 40 题**。「研究类回答必须列来源」已覆盖（`must_have_sources`，
  10 道 research 题全部启用），但「工具失败」「跨题污染」仍没有对应题目 ——
  它们难以用真实 agent 稳定复现（需要人为制造搜索失败），不是加一条 YAML 能解决的。
- ~~supervisor 的路由判定有 4 题错~~ → **已修**：4 题里 2 题是评测集自身的缺陷
  （`data-02` 题面缺日期、`chat-02` 期望与提示词矛盾），另 2 题（person 边界）
  是提示词没讲清 —— 澄清为"只要问题围绕某位**具名**科学家展开就归 person"后通过。
  当前分路由全绿：research 10/10、teach 4/4、person 4/4、observe 5/5、data 4/4、
  refuse 11/11。
