# StarForge

StarForge 是一个中文天文与航天研究助手。它把自然语言问题交给合适的专家，结合联网资料、天文计算和结构化数据作答，并在有可用来源时附上链接。

- **研究与科普**：查找天文资料、阅读网页和 PDF、解释科学概念、梳理人物与航天史。
- **观星**：按地点和日期计算观测条件，查询行星、恒星、深空天体、卫星和小天体，或推荐当晚可见的目标。
- **航天数据**：查询 NASA 每日天文图（APOD）和近地天体（NEO）数据。
- **会话与记忆**：实时显示回答、工具进度和用量，支持多轮追问、会话重命名、记忆检索与删除。

## 快速开始

需要 Python 3.14、uv、Node.js 22.20+（22 系列）或 24.12+（24 系列）。下方用 Docker Compose 启动 Redis，已有兼容的 Redis 实例时可使用原有服务。

1. 创建本地配置。

   ```powershell
   if (-not (Test-Path .env)) { Copy-Item .env.example .env }
   ```

   在 `.env` 中填入 `DEEPSEEK_API_KEY`，并确认 `DEEPSEEK_BASE_URL` 和 `DEEPSEEK_MODEL` 对应实际使用的端点与模型。

2. 启动 Redis。

   ```powershell
   docker compose -f compose.redis.yaml up -d
   ```

   使用项目自带的 Compose 配置时，在 `.env` 中填写以下地址。

   ```dotenv
   REDIS_CACHE_URL=redis://localhost:6380
   REDIS_CHECKPOINT_URL=redis://localhost:6381
   ```

   已有 Redis 时可用 `REDIS_URL` 配置共享实例。Redis 会话存储是问答服务的必需依赖。使用 Redis 向量缓存还需要实例提供 Search 功能。

3. 安装依赖、构建前端并启动。

   ```powershell
   uv sync
   npm --prefix web ci
   npm --prefix web run build
   uv run python main.py
   ```

   打开 <http://127.0.0.1:8000/>。FastAPI 同时提供前端构建产物和 API。开发前端时，可在另一终端运行 `npm --prefix web run dev`，访问 <http://127.0.0.1:5173/>，Vite 会代理 `/api` 和 `/health`。

### 可选配置

| 配置 | 用途 |
| --- | --- |
| `FIRECRAWL_API_KEY`、`BOCHA_API_KEY`、`TAVILY_API_KEY` | 补充联网搜索提供方 |
| `EMBEDDING_API_KEY`、`EMBEDDING_BASE_URL`、`EMBEDDING_MODEL`、`MILVUS_URI` | 向量缓存和长期记忆，Milvus 集合使用 1024 维向量 |
| `NASA_API_KEY`、`APIHZ_ID`、`APIHZ_KEY` | NASA 数据与历法查询 |
| `USER_ID`、`API_TOKEN` | 设置当前部署的记忆归属及 API Bearer 鉴权 |
| `JEV_API_URL`、`JEV_API_KEY` | 启用可选的前置分诊 |
| `LANGSMITH_TRACING`、`LANGSMITH_API_KEY` | 启用可选的脱敏追踪，默认关闭 |
| `JUDGE_API_KEY`、`JUDGE_BASE_URL`、`JUDGE_MODEL` | 配置真实评测的独立质量裁判 |

基础配置见 [`.env.example`](.env.example)，完整字段与默认值见 [`config.py`](src/starforge/config.py)。

## 问答与数据流

1. LangGraph 初始化本轮状态，按轮数或体量压缩较早的会话历史。安全判定、记忆加载与可选的 JEV 分诊并发运行。
2. 总指挥把请求交给研究、科普、人物、观星、数据或闲聊专家。独立子任务可以并行执行，有依赖的子任务按顺序交接。命中安全规则的请求走拒绝路径。
3. 专家收到自包含任务和预算内背景。复合请求会合成完整回答，符合条件的回答会附上评审意见。符合写入条件的知识与画像进入记忆层。
4. Redis 保存后端会话检查点，浏览器保存会话列表与消息，Milvus 保存长期知识，SQLite 保存用户画像和主题来源。

### 近期更新

- **自动会话标题**。兼容的 `deepseek-flash` 请求可在首轮结束时返回标题。复合请求采用合成回答的标题。手动名称优先，未返回标题时以首条问题生成回退名称。[实现与对照实验](docs/2026-11-15-chatbot-feature-comparison.md)
- **网页正文复用**。本地和云端抓取成功后都按 URL 缓存正文，搜索返回的正文也可复用。
- **上下文预算与摘要**。历史、记忆、画像和专家交接分别选取完整条目。达到十轮或体量阈值时分批摘要并保留最近两轮，摘要失败时继续使用原历史。[上下文工程](docs/context-engineering.md)
- **Redis 缓存与会话恢复**。精确缓存优先，未命中再做相似检索。缓存支持故障后恢复，持久会话不可用时会返回可重试错误。[Redis 部署与恢复](docs/changes/2026-11-10-Redis缓存与恢复改造.md)
- **流式进度与本地评测**。页面显示阶段、工具状态和用量，结构化事件写入 `data/logs/starforge.events.jsonl`。本地评测使用 LangSmith、AgentEvals 和 OpenEvals，区分行为检查和质量评分。[原生评测](docs/agent-eval-native.md)

### HTTP 接口

| 接口 | 用途 |
| --- | --- |
| `GET /health` | 检查 Web 服务是否响应 |
| `POST /api/ask` | 提交问题并一次性获取答案 |
| `POST /api/ask/stream` | 通过 SSE 获取回答、进度、工具和用量事件 |
| `POST /api/ask/threads/exists` | 批量查询会话检查点是否还存在 |
| `DELETE /api/ask/threads/{thread_id}` | 删除后端会话检查点 |
| `/api/memory/*` | 记忆检索、主题和画像管理 |
| `GET /api/cache/stats` | 查询缓存命中、错误、耗时和索引状态 |

两个问答接口都接收 `{"request":"今晚北京能看到什么？","thread_id":"demo"}`。使用相同的 `thread_id` 继续追问。SSE 流以 `delta` 累积正文，收到 `reset` 时清空中间稿，收到 `done` 时以该帧的 `answer` 为准。配置了 `API_TOKEN` 时，API 请求需带 `Authorization: Bearer <token>`。

## 验证

```powershell
uv run pytest -q
npm --prefix web test
npm --prefix web run typecheck
uv run --group eval python -m starforge.eval.run --mock
```

`--mock` 用于验证评测框架与数据集。真实评测、历史结果重评和评分口径见[原生评测指南](docs/agent-eval-native.md)。

后端位于 [`src/starforge/`](src/starforge/)，前端位于 [`web/`](web/)，测试位于 [`tests/`](tests/)，专项说明见[文档索引](docs/README.md)。
