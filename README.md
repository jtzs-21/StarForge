<div align="center">

# 🔭 StarForge

### 面向中文读者的天文与航天研究助手

<p><font size="5">用自然语言查证天文知识、阅读网页和 PDF、规划当晚观星，或查询 NASA 每日天文图与近地天体数据。</font></p>

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-DC382D?style=for-the-badge&logo=redis&logoColor=white)
![Milvus](https://img.shields.io/badge/Milvus-00A1EA?style=for-the-badge)
![Vue 3](https://img.shields.io/badge/Vue%203-4FC08D?style=for-the-badge&logo=vuedotjs&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white)

</div>

---

## ✨ 功能特性

- <font size="5">**多 Agent 协作**：LangGraph Supervisor 拆分复合任务，调度研究、科普、人物、当晚观星、航天数据与闲聊等专家子图，最后合成一份回答。</font>
- <font size="5">**查证与阅读**：搜索资料、阅读网页与可提取文字的 PDF，研究类回答在取得来源时附上链接，方便继续阅读或核对。</font>
- <font size="5">**当晚观星规划**：结合地点和星历给出候选天体、观测时间和方位，推荐会考虑高度角、亮度与月光干扰；观星工具支持太阳系天体、恒星、深空天体、人造卫星、小行星与彗星的名称解析。</font>
- <font size="5">**航天数据**：调用 NASA APOD（每日天文图）与 NEO（近地天体）数据工具，卫星轨道数据来自 CelesTrak，天文计算使用 Skyfield。</font>
- <font size="5">**实时进度与多轮对话**：FastAPI SSE 流式推送检索、工具运行与正文生成进度；聊天界面支持停止生成、重试、编辑问题后重新发送、重命名会话，以及复制 Markdown 和通过浏览器打印为 PDF。</font>
- <font size="5">**长期记忆**：Redis Checkpoint 保存会话检查点，Mem0 + Milvus 按主题保存和检索可复用的知识；记忆面板可浏览、检索或删除长期知识，也可以单独删除画像字段。</font>
- <font size="5">**性能优化**：首 token 延迟由 6.71s 优化至 **3.53s**。</font>

### 可以问什么

| 场景 | 试试这样问 | StarForge 会做什么 |
| --- | --- | --- |
| 天文研究 | 木星大红斑为什么是红的？请给出处。 | 检索资料，按需读取网页或可提取文字的 PDF，整理结论和来源。 |
| 科普与人物 | 给小学生讲讲引力。卡尔·萨根对行星科学有哪些贡献？ | 根据问题分别给出通俗解释或人物与科学史介绍。 |
| 当晚观星 | 今晚在北京适合看什么？在上海怎么找 M42？ | 根据地点计算可见性、观测时段和方位，推荐会考虑高度角、亮度和月光干扰。 |
| 航天数据 | 最近一张 NASA 每日天文图是什么？帮我查指定日期范围的近地天体。 | 调用 NASA APOD 或 NEO 数据工具，报告实际查到的结果。 |
| 复合请求 | 推荐今晚北京能看的目标，再讲讲其中最亮的那颗。 | 拆分任务，将前一步的观测结果交给下一位专家，最后合成一份回答。 |

<font size="5">观测结果是按星历计算的几何条件，实际能见度还取决于天气、地平线遮挡和光污染。实现细节见 [天体解析与观星实现](docs/changes/2026-10-21-天体名称解析方案.md)。</font>

---

## 🏗️ 系统架构

```mermaid
flowchart LR
    U["用户"] --> WEB["Vue 3 聊天界面<br/>web/"]
    WEB -->|"HTTP / SSE 实时进度"| API["FastAPI 接口<br/>src/app.py"]
    API --> SUP["LangGraph Supervisor<br/>任务拆分与调度"]
    SUP --> EXP["专家子图<br/>研究 / 科普 / 人物 / 观星 / 数据 / 闲聊"]
    EXP --> TOOLS["工具层<br/>搜索 · 网页与 PDF 阅读"]
    EXP --> DATA["数据工具<br/>NASA APOD / NEO · CelesTrak · Skyfield"]
    SUP <--> REDIS[("Redis<br/>Checkpoint · 缓存 · 限流")]
    EXP <--> MEM[("Mem0 + Milvus<br/>长期记忆")]
    API <--> SQLITE[("SQLite<br/>用户资料 · 记忆画像")]
```

<font size="5">一次提问可以包含多种任务：Supervisor 先拆分并调度专家，专家按需调用搜索、阅读或航天数据工具，中间结果交给下一位专家，最后合成一份回答并通过 SSE 实时推送进度。</font>

---

## 🚀 快速开始

### 1. 准备环境

| 依赖 | 用途 |
| --- | --- |
| Python 3.14 或更高版本、uv | 安装并运行 FastAPI 后端。 |
| Node.js 22.20+（22 系列）或 24.12+（24 系列）、npm | 安装和构建 Vue 前端。 |
| Docker，或已运行的兼容 Redis | 问答需要 Redis 保存会话检查点。 |
| DeepSeek API 密钥 | 启动问答服务并调用主模型。 |

<font size="5">Redis 需要带 JSON 与 Search 模块的 Redis Stack 兼容版本（`langgraph-checkpoint-redis` 依赖这两个模块），普通 `redis` 镜像不够。Mem0 长期记忆默认关闭，开启时还需要可访问的 Milvus 与 Embedding 服务。</font>

### 2. 配置环境变量

<font size="5">在项目根目录创建 `.env`（变量名如下，密钥请填写自己的，不要提交到仓库）：</font>

```dotenv
DEEPSEEK_API_KEY=your-deepseek-api-key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
REDIS_URL=redis://127.0.0.1:6379/0
```

<font size="5">其余常用可选变量：`NASA_API_KEY`（APOD/NEO 数据，未配置时部分数据工具不可用）、`MEM0_ENABLED`、`MEM0_MILVUS_URL`、`MEM0_MILVUS_TOKEN`、`MEM0_EMBEDDER_*`（长期记忆）、`STARFORGE_DATA_DIR`、`STARFORGE_DB_PATH`、`STARFORGE_MEM0_HISTORY_DB_PATH`（数据目录与数据库路径）、`CORS_ALLOWED_ORIGINS`（跨域来源）、`LLM_TIMEOUT_SECONDS`、`LLM_MAX_RETRIES`、`MEMORY_IDLE_SECONDS`、`MEMORY_WORKER_POLL_SECONDS`、`MEMORY_MAX_ATTEMPTS`、`MEMORY_RETRY_BASE_SECONDS`、`MEMORY_LEASE_SECONDS`（超时与记忆任务调优）。具体默认值与说明以 `src/config.py` 为准。</font>

### 3. 安装与启动

```bash
git clone https://github.com/jtzs-21/StarForge.git
cd StarForge
uv sync --locked
npm --prefix web ci
npm --prefix web run build
uv run python main.py
```

<font size="5">打开 http://127.0.0.1:8000 使用聊天界面，接口文档在 http://127.0.0.1:8000/docs 。前端开发调试可另开终端运行 `npm --prefix web run dev`，访问 http://127.0.0.1:5173 。</font>

### 4. 验证

```bash
uv run pytest -q
npm --prefix web test
npm --prefix web run typecheck
npm --prefix web run build
```

<font size="5">后端测试不访问真实外部服务；`tests/eval/` 下另有 57 道真实模型评测题，运行方式见该目录说明。</font>

---

## 🔌 HTTP API

| 接口 | 说明 |
| --- | --- |
| `POST /api/chat` | 提交问题，以 SSE 推送检索、工具与生成进度。 |
| `GET /api/conversations` | 会话列表（可分页）。 |
| `GET /api/conversations/{id}` | 会话详情与消息。 |
| `PATCH /api/conversations/{id}` | 重命名会话。 |
| `DELETE /api/conversations/{id}` | 删除会话。 |
| `POST /api/conversations/{id}/branch` | 从指定消息分叉新会话。 |
| `GET /api/profile` / `PATCH /api/profile` | 读取 / 更新用户资料。 |
| `GET /api/memory` / `GET /api/memory/search` | 浏览 / 检索长期记忆。 |
| `DELETE /api/memory/{id}` / `DELETE /api/memory/profile/{field}` | 删除长期知识 / 画像字段。 |
| `GET /api/health` | 健康检查。 |

---

## ❓ 常见问题

| 现象 | 排查 |
| --- | --- |
| 问答接口报错或无响应 | 确认 Redis 已启动且带 JSON/Search 模块，检查 `.env` 中 `REDIS_URL` 与 DeepSeek 密钥。 |
| NASA 数据查不到 | 配置 `NASA_API_KEY` 后重启服务。 |
| 长期记忆不可用 | 确认 `MEM0_ENABLED` 已开启，且 Milvus 与 Embedding 服务可访问。 |
| 前端页面打不开 | 先执行 `npm --prefix web run build` 再启动后端，或用 `npm --prefix web run dev` 调试。 |

---

## 📁 项目结构

```text
StarForge/
├── main.py            # 启动入口
├── pyproject.toml     # Python 依赖与工具配置（uv）
├── src/               # 后端：FastAPI 接口、LangGraph 专家与工具、记忆与配置
├── web/               # Vue 3 + Vite 前端（package.json 在此目录）
├── tests/             # 后端测试与真实模型评测题（tests/eval/）
├── scripts/           # 辅助脚本
├── docs/              # 设计与变更文档
└── PRODUCT.md         # 产品说明
```

---

<div align="center">

<p><font size="5">🏠 <a href="https://github.com/jtzs-21">返回作者主页</a></font></p>

</div>

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=7AA2F7&height=90&section=footer" alt="footer" />
