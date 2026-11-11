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
summarize（≥10 轮或历史超体量时分批压缩，保留最近两轮）
   ↓
load_memory（统一检索：Redis 问答缓存 → Milvus 混合检索 → 搜索缓存）
   ↓
supervisor（安全门 + 路由到 7 类之一）
   ↓
专家：research / teach / person / observe / data / chat / refuse
   ↓
reviewer（研究/科普/人物经评审：只出建议，不打回；其余路由直接沉淀）
   ↓
memory_postprocess（判断 skip/new/update + 提取画像）
   ↓
profile_updater（写画像）
   ↓
memory_creator / memory_updater（后台线程沉淀，不阻塞回答）
```

`refuse` 直接到 END（拒绝内容不沉淀记忆）。

**一处编排设计照抄开源实现**（不是自己想的，出处见下面的注释与
[docs/2026-09-12-stage-reference-driven.md](docs/2026-09-12-stage-reference-driven.md)）：

- **`begin_turn` 集中重置**（照 open_deep_research 的 channel 设计）：按轮字段原先靠
  每个入口各手写一遍，漏一个就跨轮残留（评审语串轮、工具轨迹串轮）。
  现在只有这一处需要维护。

`conversation` 的"平时追加、摘要时整体替换"由字段上的 `operator.add` reducer 加
LangGraph 内建的 `Overwrite` 实现（见 `summarize_node`）—— 于是"本轮上下文"与
"跨轮历史"共用一个字段而互不干扰。

> **2026-09-12 删除了两套机制**：**证据门控**（`evidence.py`，判定回答有无外部依据并在
> 无依据时拦下沉淀）与**有界重规划**（`replan`，判定失败时回退重跑专家，`MAX_REPLAN=2`），
> 连同它们依赖的 **引用核对**（`citations.py`）。理由：引用核对自己承认做不到
> （确定性代码区分不了"凭知识写的真来源"与"真编造"，只能降级成一句日志），
> 且有界重跑每轮要多等 20~30 秒 —— 与已经删掉的评审打回重跑是同一笔代价。
>
> **删掉证据门控的代价要记住**：它断开过一个自我强化环 ——
> 一次没联网的回答 → 落库 → 下次同类问题高置信命中记忆 → 走"禁用搜索"的记忆版 agent
> → 又产出无来源内容 → 又落库。这个环现在重新打开了。
> 详见 [docs/2026-09-12-stage9-remove-evidence-gate.md](docs/2026-09-12-stage9-remove-evidence-gate.md)。

### 记忆系统

上下文注入统一经过预算选择：历史优先保留最近问答，记忆与画像按完整条目选取，
专家只接收自包含任务和有限背景。超预算资料通过原有工具按需补查；摘要失败保留原历史。
预算配置、信任边界及观测事件见 [上下文工程](docs/context-engineering.md)。

四层，职责不同：

| 层 | 存哪 | 取用方式 |
|---|---|---|
| 用户画像 | SQLite `user_profile` | 每轮注入 |
| 长期记忆 | Milvus `starforge_memory` | 语义 + 中文 BM25 双路 RRF 融合检索 |
| 主题来源 | SQLite `topic_sources` | 随主题详情显示一次 |
| 会话上下文 | Redis checkpointer | 按 thread_id |

长期记忆的**写入与检索由 Mem0 负责**（2026-09-12 换回，见
[docs/2026-09-12-stage12-back-to-mem0.md](docs/2026-09-12-stage12-back-to-mem0.md)）：
`memory.save_research` 调 `Memory.add(infer=True)` 让它自己提炼，
中文/时效/不泛化那几条规则作为 `custom_instructions` 传进去；
检索走 `Memory.search()`（它内部做 dense + BM25 融合）。
`store.py` **保留**，负责定义集合 schema（中文 analyzer + BM25）与列表/主题/计数/删除
这类管理查询 —— mem0 直接复用我们这个集合，一条记忆都不迁移。
写入前仍由 `memory_postprocess` 的决策 LLM 判 skip/new/update —— **没有确定性闸**
（原先那道证据门控已于 2026-09-12 删除）。

⚠️ **换回 mem0 引入了两类静默失败**，都有测试守着
（`tests/memory/test_mem0_compat.py`）：它的**英文**词形还原会把含数字的中文从第一个
ASCII 边界截断、而残片会覆盖 `text` 字段（已打补丁中和）；它的
`search()` 参数名是 `top_k`，传 `limit=` 会被 `**kwargs` **静默吞掉**、不报错。

**来源是主题级的，不是每条记忆一份。** 原先每条都挂着整段回答的 URL 列表 ——
实测 310 个挂载槽位只对应 57 个真实 URL，**81.6% 是重复**，而回答里绝大多数行标的是
「搜索结果」「APOD」这种**名字**，事实与 URL 的对应关系本来就还原不出来。
mem0 的抽取输出里压根没有 sources 字段。现在一个主题存一份（`topic_sources` 表），
界面在主题头显示一次；来源比最新记忆旧时如实标成「历史来源」。

这套改写有量化验证（`eval/mem_run.py`，4 条 fixture × 3 次取均值）：
**0.663 → 0.915**，四个 fixture 均提升，语言漂移 4/12 → 0/12，平均 recall 0.711 → 0.875。
存档 `data/eval-runs/baseline-memq2` 与 `data/eval-runs/after-all`（都是 `mode=real, repeat=3, judge=True`，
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
| `notice` | **附在回答末尾的说明** | 随回答持久化，刷新仍在（**当前后端已无产出方**，见下） |
| `reset` | **作废已显示的正文、重新开始** | 清空当前气泡重来（**当前后端已无产出方**，见下） |
| `usage` | 一次模型调用的用量与生成耗时 | 累加进底部状态条 |
| `tool_time` | **一批**工具跑完的总耗时 | 同上 |
| `error` | 异常 | 追加到正文末尾 |

`status` 与 `notice` 必须分开：`status` 只在尚无正文时展示（它说的是"还在等什么"），
而附在回答末尾的说明**总是发生在正文之后**，走 status 会被静默丢掉。

> **`notice` 与 `reset` 现在没有产出方了**：`notice` 原先只由证据门控产出、`reset` 只由
> 有界重规划产出，两者已于 2026-09-12 删除。前端与冒烟脚本仍在渲染/注入这两个帧
> （`MessageBubble.vue`、`store.ts`、`scripts/smoke.mjs`），**暂未清理** —— 那是一次
> 独立的前端改动，没有跟着后端一起做。

**工具失败要看得见**：`tool_result` 里 `ok=false` 的那条会标出来。原先工具结果被整条丢弃，
于是搜索挂了在界面上完全不可见——用户只看到一个没有来源的回答。

`tool_time` 按**批**报而不是按工具报：一次模型响应会**同时**派发好几个工具
（实测一次研究 10 次工具调用只对应 7 次模型调用）。逐个相加会把并行的几个重复计几遍，
只记第一个又会让多数报 0（第一版就是这样，实测 10 次里 7 次是 0）。
取"这一批从派发到最后一个返回"的墙钟跨度：并行自然只算一次，也正是用户等的那段。

### 底部状态条

界面底部实时显示本会话真实花掉的账。做成**数据卡**：每项是"大号衬线数字 + 一行小标签"，
之间用发丝竖线分栏 —— 数字大、标签小之后，扫一眼先看到的是**数**：

```
  1   │   12   │   7    │   7.4s   │   57   │  6.4K  │  2.4K
 轮       步     次工具    首字平均    tok/s   输入 tok  输出 tok
```

（窄屏下会折行，折行之后竖线失去意义，所以 ≤768px 不画线。）

数据全部来自上面的 `usage` / `tool_time` 帧，没有估算。**三类时间口径分开报**
（首字等待 / 模型生成 / 工具执行）—— 它们相加不等于会话时长（检索、路由、排队都在外），
合成一个"总耗时"会很好看，但真慢下来时定位不到是哪一段。悬停每项有口径说明。

前缀缓存命中率**不在这条上展示**（帧里带着这个字段，服务端 `usage_log` 照常记进日志）。
判断是这个数字对使用者没有可操作性 —— 它主要由提示词顺序决定，用户看多少遍也改不动它。

### 界面

**首屏直接是聊天**。空会话时聊天区显示欢迎态：轨道动画 + 两条反向跑马灯（示例问题）。
点问题只**填进输入框**、不直接发送 —— 那些查询真会联网，误点一下要等几十秒。

聊天区：深空底 + 四层视差星场 + 星云 + 偶发流星（`Starfield.vue`，纯 CSS，
位移量等于平铺周期所以循环无缝、不依赖视口尺寸）；面板是**半透明玻璃**而不是不透明深色
—— 否则星空只剩侧边一条缝，主题白做。

字体自托管（jsDelivr 的 @fontsource 镜像，产物在 `web/public/fonts/`）：
`fonts.googleapis.com` 在部分网络下不可达，按原样写不会报错，只会静默回退到系统字体
—— 页面不报错，只是长得不是你设计的样子。

**聊天界面的功能**：
- **滚动跟随**：离底 80px 以内才跟随新内容；往上翻会停在那儿并浮出「回到最新」，不会把
  正在读历史的用户拽回底部。打开一段有历史的会话直接落在最新一条。
- **消息操作**：复制（**原始 Markdown**，不是渲染后的 HTML）/ 重新生成 / 编辑重发 / 导出 md / 打印 PDF。
- **错误与中断结构化呈现**：错误是独立区块（暖橙 + 可点的「重试」），中止是另一套
  （不用告警色 —— 那是用户自己的决定）。原先两者都被拼进正文的 `⚠️ …` 里，
  与"模型就是这么说的"长得一模一样。
- **单条导出**：`.md` 直接下载（正文一字不改，只套一层信封头）；PDF 走浏览器原生打印，
  不引 jsPDF/html2canvas（那两个对中文与复杂排版的支持都比浏览器差）。
- **会话重命名**：双击或点重命名按钮，回车确认、Esc 取消。

**尊重系统的"减少动态效果"**：`prefers-reduced-motion: reduce` 时星空仍在但不再漂移/闪烁，
其余动画也被压到瞬间完成（降级规则在 `main.css`，用户可在提示条上显式覆盖）。

> ⚠️ 星空层必须是 `.app-layout` 的**兄弟**，不能放进它里面。放进去的话它是"定位元素 +
> `z-index: 0`"，而侧栏/聊天区是静态元素 —— 同一层叠上下文里定位元素画在静态元素**之上**，
> 整片星空会盖住界面（实测症状：底部状态条框量得到、`elementFromPoint` 也命中它，
> 就是一个像素都不画，而"文字在不在 DOM 里"的断言照样全绿）。
> 冒烟测试里有一条专门钉这个结构。

> ⚠️ 别对 `.app-layout` 做 opacity 动画。祖先透明度 <1 会让它成为 backdrop root，
> 玻璃面板的 `backdrop-filter` 就采不到布局之外的星空，动画期间所有面板会集体"拍平"。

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
# 1. 单元测试（离线，约 2 分钟）
python -m pytest -q
#    305 个。默认测试离线且不依赖外部服务；Milvus 实例相关用例在服务不可达时自动跳过。
#    其中 test_expert_prompt_assembly.py 钉的是专家节点的**提示词拼装** ——
#    这类 bug 不报任何错，只是提示词里少几段、模型表现得"笨一点"，
#    所以只能靠截获提示词原文来断言（见 docs/2026-09-12-fix-researcher-prompt.md）。

# 2. 端到端测评（40 题，真实调用 agent + 搜索 + judge，约 1 小时）
python -m starforge.eval.run --seed --clean-redis
python -m starforge.eval.run --mock          # 离线验证判定引擎，秒级
#    跑完在 data/eval-runs/<时间戳>/ 出 report.md 与 summary.json
#    每题增量落盘：跑到一半被 Ctrl-C / 余额耗尽时，已跑完的题还在
#    最近一次：40/40，均分 1.00，INVALID 0（data/eval-runs/stage7-full）
#    **但要连同这条一起读**：这 40 题全是 stage=neutral 的冷库题，
#    seed_topic / expects_memory_high 一个都没用上（--seed 预置了种子记忆，
#    但没有一道题会去消费它们）。所以它是**冷库场景**的回归网
#    （路由 / 工具轨迹 / 回答内容），**测不了"记忆检索有没有退化"**。
#    唯一与记忆有关的信号是反向的：冷库题意外命中记忆（contaminated_by_memory）。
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
#    跑在 memq_ 前缀的沙箱集合上，不会碰生产记忆库（主题来源表也按 scope 隔离）
#    判据版本写在 summary.json 的 criteria 里；跨版本对比会被 render() 直接拒绝

# 4. 前端冒烟（需后端起着 + 前端已构建）
cd web && npm run smoke
#    用系统已有的 Edge/Chrome 驱动真实页面，验证首屏、输入框聚焦、
#    记忆库弹层、消息操作、错误与中断的呈现、打印样式、以及流式帧的渲染
#    （用带延迟的 fetch mock，不发真请求、不烧模型额度）。69 项。
#    截图落在 web/.smoke/。
#    注意：无头 Chrome 默认报 `prefers-reduced-motion: reduce`，所以截图里
#    星空是静止的 —— 那是降级规则生效，不是动画没写。
#    后端不在 8000 上时：SMOKE_BASE=http://127.0.0.1:<port>/ npm run smoke
```

**测评为什么要关掉两个开关**（`eval/runner.py` 里逐条注明了原因）：
记忆沉淀 + L1/L3 语义缓存。前者是写、后者是读，但都**跨题共享**，
会让后面的题吃到前面同主题题的产物，结果就依赖题目顺序、不可复现。
踩过两次坑，第一次是跨会话工作记忆（**那块 2026-09-12 已整体删除**）；
第二次是下面这个：
语义缓存在这轮**期间**被填进去（`--clean-redis` 也挡不住，它只在开跑前清一次）。

## 目录结构

```
main.py                 启动入口（python main.py）
data/                   运行时数据，整个目录不入库
                        记忆库 starforge_memory.db / 日志 logs/ / 评测产物 eval-runs/
                        （星历 de421.bsp 不在这里，由 skyfield-data 依赖提供）

src/starforge/
├── api.py              FastAPI 应用（含前端产物托管）
├── config.py           .env 配置项定义
├── core/               基础设施：与业务无关，各层都可依赖
│   ├── cache.py            Redis 缓存 + 语义缓存
│   ├── store.py            Milvus 直连：集合 schema（中文 analyzer + BM25）+ 管理查询
│   ├── textutil.py         生产与评测共用的文本工具（JSON 容错解析 / bigram / 来源抽取）
│   └── exception_handlers.py
├── sources/            外部数据源：向进程之外取数据的地方
│   ├── almanac.py          万年历（apihz.cn）：农历 / 节气 / 值日星宿
│   ├── astronomy.py        观星计算：Skyfield 定位 + 日落/月照（确定性）
│   ├── nasa.py             NASA APOD / NEO
│   └── memory.py           记忆对外 API：Mem0 写入/检索 + 画像/衰减
├── orchestration/      编排：谁能被调用、按什么顺序调用
│   ├── agents.py           各专家 agent 的构建（模型/工具/中间件/提示词）
│   └── multiagent.py       LangGraph 图：18 个节点 + 路由函数 + 流式事件
├── tools/              工具定义（搜索/抓取/NASA/观测/历法/记忆）
│   └── contract.py         工具失败契约：失败时统一返回哨兵
├── middleware/         日志与安全中间件
├── routers/            HTTP 端点
└── eval/               测评与度量

tests/                  按被测对象分组，与源码结构对应
├── conftest.py         统一把 src/ 加进 import 路径（各测试文件不再自己算层级）
├── memory/  storage/   记忆层 / 缓存与存储
├── eval/    agent/     评测 / 编排与提示词
└── domain/  api/       领域计算（天文/历法/搜索/文本）/ HTTP 层

web/                    Vue 3 + TypeScript + Vite 前端
├── src/components/     ChatArea / ConversationList / MessageBubble / ChatInput
│                       MemoryModal / Starfield（星空背景）
│                       StatsBar（底部实时用量卡）/ MotionNotice（系统关了动画时的提示条）
├── src/styles/main.css 设计 token（换主题只改这一处 :root）+ 自托管 @font-face + @media print
├── src/store.ts        响应式会话状态 + 流式收发 + 用量累加 + 消息操作
├── src/shell.ts        动效资格（canAnimate）
├── src/motion.ts       动效偏好：默认跟随系统，用户可显式覆盖并记住
├── src/api.ts          所有请求收口（含手写 SSE 解析）
├── src/utils/          markdown 渲染 / 剪贴板（含非安全上下文兜底）/ 导出与打印
├── public/fonts/       自托管字体（woff2）
└── scripts/smoke.mjs   浏览器冒烟测试（69 项）

docs/                   文档
├── changes/            逐次改动记录（按日期）
├── stages/             阶段文档（按阶段号）
├── reports/            专项分析报告
├── learning/           早期学习笔记
├── superpowers/        设计稿与计划
└── *.md                README（导读 + 旧路径对照表）+ 三份总纲
                        agent-eval / agent-eval-v2 / memory-system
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
- **一次问答只跑一遍专家**（2026-09-12 起）：有界重规划已删除，专家不再被回退重跑。
  好处是等待时间可预测；代价是一名没联网就作答的研究员**不会被要求重做**。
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
- **多模态（上传图片提问）按用户要求暂缓**，未做任何改动、也没留半成品。
  落地前要先解决三件事：后端没有上传端点（现有路由只有 ask / threads / memory /
  health / 前端）、模型链路是纯文本的（视觉模型要另配）、以及要给它一个可写目录约定。
- **「重新生成」会丢弃该轮之后的消息**（设计选择而非缺陷）：中途重新生成本质上就是
  放弃那条时间线；偷偷保留后续消息会让模型看到的上下文与界面显示的对不上。
- **消息操作条默认半透明、悬停才浮出**是刻意的：常驻会让长会话显得聒噪。
  触摸设备没有 hover，那里用 `@media (hover: none)` 始终显示 —— 否则等于没有。
- **状态条的数字用 Prata 衬线**，其单个数字 `1` 是一根很细的笔画，所以"1 轮 · 1 步"
  这类全是 1 的读数看着偏虚（多位数没问题）。放大到 3× 目视确认过层次是对的，
  不打算为一个字形再加一套字体。
