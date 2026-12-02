# StarForge - 太空研究与观测规划多Agent平台

StarForge 面向喜欢观星、阅读科普或追踪航天消息的中文读者。你可以用一句话提出问题，从“木星大红斑为什么是红的”问到“今晚在北京能看到什么”，也可以查询 NASA 每日天文图或指定日期范围的近地天体。研究类回答会在取得来源时附上链接，方便你继续阅读或核对。观星类回答会结合地点和星历，给出候选天体、观测时间和方位。

一次提问可以包含多种任务。比如问“今晚有什么适合用双筒望远镜看的目标，再解释其中最亮的一颗为什么亮”，系统可以先让观星专家计算候选目标，再把结果交给科普专家解释，最后合成一份回答。遇到需要查证的问题，专家可以搜索网页、读取 PDF 正文或调用 NASA 数据工具。

你可以在 Web 界面看到检索、工具运行和正文生成的进度，并沿用原会话追问。配置长期记忆后，StarForge 还能按主题保存和检索可复用的知识。项目使用 LangGraph 编排专家，FastAPI 提供接口，Vue 提供聊天界面。

## 可以问什么

| 场景 | 试试这样问 | StarForge 会做什么 |
| --- | --- | --- |
| 天文研究 | 木星大红斑为什么是红的？请给出来源。 | 检索资料，按需读取网页或可提取文字的 PDF，整理结论和来源。 |
| 科普与人物 | 给小学生讲讲引力。卡尔·萨根对行星科学有哪些贡献？ | 根据问题分别给出通俗解释或人物与科学史介绍。 |
| 当晚观星 | 今晚在北京适合看什么？在上海怎么找 M42？ | 根据地点计算可见性、观测时段和方位。推荐会考虑高度角、亮度和月光干扰。 |
| 航天数据 | 最近一张 NASA 每日天文图是什么？帮我查指定日期范围的近地天体。 | 调用 NASA APOD 或 NEO 数据工具，报告实际查到的结果。 |
| 复合请求 | 推荐今晚北京能看的目标，再讲讲其中最亮的那颗。 | 拆分任务，将前一步的观测结果交给下一位专家，最后合成一份回答。 |

观星工具支持太阳系天体、恒星、深空天体、人造卫星、小行星和彗星的名称解析。观测结果是按星历计算的几何条件，实际能见度还取决于天气、地平线遮挡和光污染。[天体解析与观星实现](docs/changes/2026-10-21-天体名称解析方案.md)

聊天界面支持停止生成、重试、编辑问题后重新发送、重命名会话，以及复制 Markdown 和通过浏览器打印为 PDF。记忆面板可以按主题浏览、检索或删除长期知识，也可以单独删除画像字段。

## 快速开始

### 1. 准备环境

| 依赖 | 用途 |
| --- | --- |
| Python 3.14 或更高版本、uv | 安装并运行 FastAPI 后端。 |
| Node.js 22.20+（22 系列）或 24.12+（24 系列）、npm | 安装和构建 Vue 前端。 |
| Docker Compose，或已运行的兼容 Redis | 问答需要 Redis 保存会话检查点。项目提供两实例配置。 |
| DeepSeek API 密钥 | 启动问答服务并调用主模型。 |

在项目根目录运行对应的命令。

**Windows PowerShell**

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

**macOS、Linux 或 WSL 的 Bash**

```bash
test -f .env || cp .env.example .env
```

### 2. 配置模型和 Redis

在 `.env` 中填写真实的模型密钥。使用自带 Compose 配置时，填写两个 Redis 地址。

```dotenv
DEEPSEEK_API_KEY=填入你的密钥
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
REDIS_CACHE_URL=redis://localhost:6380
REDIS_CHECKPOINT_URL=redis://localhost:6381
```

```bash
docker compose -f compose.redis.yaml up -d
docker compose -f compose.redis.yaml ps
```

Compose 将缓存和会话分开。缓存实例允许淘汰旧键，会话实例开启 AOF 并使用持久卷。已有 Redis 时，可清空两个独立地址并设置 `REDIS_URL`，应用会共用该实例。会话实例需要 Redis JSON 和 Search 功能，向量缓存也需要 Search。切换已有部署的会话地址前，先迁移旧检查点。[Redis 部署与恢复](docs/changes/2026-11-10-Redis缓存与恢复改造.md)

### 3. 构建并启动

```bash
uv sync
npm --prefix web ci
npm --prefix web run build
uv run python main.py
```

启动后访问 <http://127.0.0.1:8000/>，发送“今晚在北京适合看什么？”。FastAPI 在同一个端口提供页面和 API。交互式接口文档位于 <http://127.0.0.1:8000/docs>。

前端开发时，保留后端进程，并在另一终端运行 `npm --prefix web run dev`。然后打开 <http://127.0.0.1:5173/>，Vite 会代理 `/api` 和 `/health` 到后端，并在前端改动后刷新页面。

### 按功能补充配置

| 配置 | 用途 |
| --- | --- |
| `DEEPSEEK_BASE_URL`、`DEEPSEEK_MODEL` | 指定模型端点和模型名。兼容的 `deepseek-flash` 首轮回复可返回原生会话标题。 |
| `FIRECRAWL_API_KEY`、`TAVILY_API_KEY`、`BOCHA_API_KEY` | 配置备用搜索提供方。Firecrawl 也用于本地网页抓取失败后的云端抓取。 |
| `EMBEDDING_API_KEY`、`EMBEDDING_BASE_URL`、`EMBEDDING_MODEL` | 启用向量检索。接入项目现有长期记忆集合时，embedding 模型须输出 1024 维向量。 |
| `MILVUS_URI` | 启用长期知识写入与检索时使用的 Milvus 地址，默认 `http://localhost:19530`。 |
| `NASA_API_KEY`、`APIHZ_ID`、`APIHZ_KEY` | 分别用于 NASA NEO 查询和当日历法查询。APOD 读取 NASA Science RSS。 |
| `USER_ID`、`API_TOKEN`、`CORS_ORIGINS` | 设置部署使用的记忆身份、API Bearer 鉴权和允许的跨域来源。 |
| `CONTEXT_*` | 设置历史、摘要、记忆、画像和专家交接的预算，以及清理旧工具结果的阈值。 |
| `JEV_API_URL`、`JEV_API_KEY` | 接入可选的前置分诊，满足快路径条件时减少一次总指挥模型调用。 |
| `LANGSMITH_TRACING`、`LANGSMITH_API_KEY`、`LANGSMITH_PROJECT` | 启用脱敏追踪，默认关闭。 |
| `JUDGE_API_KEY`、`JUDGE_BASE_URL`、`JUDGE_MODEL` | 为真实评测指定独立的质量裁判。 |

最小配置可以运行基本问答。长期知识功能需要 Milvus 和 embedding 配置。联网搜索会依次尝试已配置的 DeepSeek、Firecrawl、Tavily 和博查。模型端点和搜索端点分别调用。

配置模板见 [`.env.example`](.env.example)，应用字段见 [`config.py`](src/starforge/config.py)。

## 架构与数据流

```mermaid
flowchart TD
    A["Vue 聊天界面或 API 客户端"] --> B["FastAPI 问答入口"]
    B --> C["初始化本轮并按需压缩历史"]
    C --> D["并行执行安全判断、记忆加载与可选分诊"]
    D -->|通过| E["总指挥分派任务"]
    D -->|拒绝| F["生成拒绝回复"]
    E --> G["专家调用工具并产出答案"]
    G --> H["合成复合回答与按需评审"]
    H --> I["按条件处理知识和画像"]
    I --> J["完成本轮"]
    F --> J
```

- **任务分派**。研究、科普、人物、观星、数据和闲聊走各自的专家路径。独立子任务可以并行执行，有依赖的子任务按顺序交接。符合条件的回答会附上评审意见。
- **上下文预算**。总指挥筛选相关背景，专家收到自包含任务和有限的背景。达到十轮或历史体量阈值时分批摘要并保留最近两轮，摘要失败时保留原历史。[上下文工程](docs/context-engineering.md)
- **会话标题**。兼容的首轮回复可以返回原生自动标题，复合问题使用合成回答的标题。手动名称优先，未收到标题时使用首条问题的节选。[会话标题实现与实验](docs/2026-11-15-chatbot-feature-comparison.md)
- **查询缓存**。问答和搜索优先查精确缓存，未命中再尝试相似检索。搜索返回的正文，以及本地或云端抓取成功的正文，都可以按 URL 复用。[缓存与恢复](docs/changes/2026-11-10-Redis缓存与恢复改造.md)

| 数据 | 存储 | 生命周期 |
| --- | --- | --- |
| 会话列表、可见消息和名称 | 浏览器 `localStorage` | 用于在同一浏览器中恢复界面。 |
| 后端会话检查点 | Redis | 按 `thread_id` 恢复追问上下文，默认 30 天有效，读取会续期。 |
| 问答、搜索和网页结果 | Redis | 按类别分别过期，网页正文默认缓存一小时。 |
| 长期知识 | Milvus | Mem0 提炼知识并写入，查询结合向量、中文 BM25 和重排。 |
| 用户画像与主题来源 | SQLite `data/starforge_memory.db` | 保存画像及主题来源，供后续问答和记忆面板使用。 |

会话过期后，浏览器仍可能显示旧消息。下一次请求会建立新的后端上下文。[记忆系统](docs/memory-system.md)

## HTTP API

| 方法与路径 | 用途 |
| --- | --- |
| `GET /health` | 检查 Web 进程是否响应。 |
| `POST /api/ask` | 返回完整答案、路由标签和命中的记忆条数。 |
| `POST /api/ask/stream` | 通过 SSE 返回回答和执行进度。 |
| `POST /api/ask/threads/exists` | 接收 `{"thread_ids":["observation-demo"]}`，批量确认服务端检查点是否存在。 |
| `DELETE /api/ask/threads/{thread_id}` | 删除指定会话的后端检查点。 |
| `POST /api/memory/search` | 接收 `query`，可选 `limit`、`include_old` 和 `min_score`。 |
| `GET /api/memory/count`、`/list`、`/topics`、`/topic/{topic}`、`/profiles` | 查看记忆数量、知识列表、主题详情和画像。表中的短路径均接在 `/api/memory` 后。 |
| `DELETE /api/memory/delete/topic/{topic}`、`/api/memory/delete/profile/{key}` | 删除某个知识主题或画像字段。 |
| `GET /api/cache/stats` | 查看缓存命中、错误、延迟和索引状态。 |

### 普通请求

```powershell
$body = @{ request = '今晚北京适合观测什么？'; thread_id = 'observation-demo' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/api/ask' -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

响应包含 `route`、`answer` 和 `memory_hits`。重复使用同一个 `thread_id` 可以追问，新的会话应使用独立 ID。配置 `API_TOKEN` 时，在 API 请求头中加入 `Authorization: Bearer <token>`。PowerShell 可用 `-Headers @{ Authorization = "Bearer $token" }`，其中 `$token` 是你配置的值。

### 流式请求

下面的 curl 示例可在 Bash 或 WSL 中运行。在启用了鉴权的部署中，加上 `-H "Authorization: Bearer $API_TOKEN"`，并先在当前 Shell 中设置 `API_TOKEN`。

```bash
curl -N http://127.0.0.1:8000/api/ask/stream \
  -H 'Content-Type: application/json' \
  --data-binary '{"request":"其中哪个目标最容易找到？","thread_id":"observation-demo"}'
```

| SSE 字段 | 客户端处理 |
| --- | --- |
| `status`、`tool_start`、`tool_result` | 更新阶段和工具状态，可用调用 ID 匹配并行工具的开始与结束。 |
| `thinking`、`delta` | `thinking` 用于临时过程展示，`delta` 累积为回答正文。 |
| `usage`、`tool_time` | 统计模型用量、生成耗时和按批记录的工具时间。 |
| `reset` | 清空中间正文，继续接收后续内容。 |
| `done`、`answer` | `done: true` 表示正常完成，以同一帧的 `answer` 为最终正文。首轮可能附带 `title` 和 `title_source`。 |
| `error` | 显示失败原因。未收到完成帧就断开时，应提示回答中断。 |

## 测试与评测

```bash
uv run pytest -q
npm --prefix web test
npm --prefix web run typecheck
npm --prefix web run build
uv run --group eval python -m starforge.eval.run --mock
```

后端测试覆盖编排、工具、记忆、存储和 HTTP 接口。真实 Redis 集成测试需显式设置 `STARFORGE_TEST_REDIS_URL`，建议使用独立测试实例。部分存储测试需要本地 Milvus 可用。

主评测集共 57 道题，覆盖单意图、复合请求和拒绝场景。`--mock` 校验数据集和判定流程。要抽查真实模型的回答，可指定题目和重复次数。

```bash
uv run --group eval python -m starforge.eval.run \
  --ids v2-data-02,v2-research-01 --concurrency 2 --repeat 3
```

真实评测会调用相关模型和工具，配置独立裁判后可以评分。结果默认写入 `data/eval-runs/`，包含逐题结果、汇总及 Markdown 报告。评分语义、重评和配对比较见[原生评测指南](docs/agent-eval-native.md)。题目与出处见[评测集说明](docs/agent-eval-v2.md)。

## 常见问题

| 现象 | 检查方法 |
| --- | --- |
| 启动时报缺少模型密钥 | 确认从项目根目录启动，检查 `.env` 中的 `DEEPSEEK_API_KEY`。 |
| 首页显示“前端尚未构建” | 运行 `npm --prefix web ci` 和 `npm --prefix web run build`，然后重启后端加载静态资源。 |
| `/health` 正常，提问提示会话存储不可用 | 检查 `REDIS_CHECKPOINT_URL` 或 `REDIS_URL`，确认 Redis 可连接且支持 JSON 和 Search。`/health` 只检查 Web 进程。 |
| 普通问答返回 401 | 检查请求是否带了与 `API_TOKEN` 匹配的 Bearer 令牌。 |
| 能问答，但长期记忆无结果 | 确认 Milvus 正常，检查 embedding 密钥、端点、模型和向量维度。 |
| 搜索或抓取失败 | 查看聊天界面的处理详情，检查对应提供方的配置和配额，并查看本地日志。 |

日志位于 `data/logs/`。`starforge.log` 适合查看启动和运行错误，`starforge.events.jsonl` 可按 `request_id` 串联阶段、工具和耗时。也可用 `/api/cache/stats` 检查缓存是否命中或降级。

## 项目目录

| 目录 | 内容 |
| --- | --- |
| [`src/starforge/orchestration/`](src/starforge/orchestration/) | 专家编排、上下文选择、会话摘要和流式输出。 |
| [`src/starforge/tools/`](src/starforge/tools/) 与 [`sources/`](src/starforge/sources/) | 搜索、抓取、NASA、天文计算、记忆检索和工具接口。 |
| [`src/starforge/core/`](src/starforge/core/) 与 [`routers/`](src/starforge/routers/) | Redis、Milvus、请求协调、鉴权与 HTTP API。 |
| [`src/starforge/eval/`](src/starforge/eval/) | 题库、评估器、运行器和报告。 |
| [`web/`](web/) 与 [`tests/`](tests/) | Vue 界面和后端自动化测试。 |
| [`docs/`](docs/README.md) | 专项说明、部署细节和实验记录。 |
