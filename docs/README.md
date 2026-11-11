# docs/ 导读

## 先说最重要的一条

**本目录下的日期文档（`changes/` `stages/` `reports/` `learning/`）都是当时的快照，不是现状描述。**

它们记的是"那天为什么这么改、当时怎么验证的"，里面的**文件路径、模块名、行号都只在那天成立**。
其中不少文件**现在已经不存在了**（`evidence.py`、`research.py`、`report.py`、`logging.py`、
`cli.py`、`citations.py`、`extraction.py`，以及 `test_evidence_gate_graph.py`、
`test_working_memory.py` 等一批测试），是在后续重构里删掉的。

所以：**照着日期文档去找代码，找不到是正常的。** 想了解现在的结构看根目录 `README.md` 的
「目录结构」一节；想知道某次改动的动机，再回来看这里对应那天的那篇。

我们**刻意没有**去批量改写这些文档里的路径 —— 那样只会修好"目录搬迁"这一种漂移，
让文档看起来和代码对上了，而"文件已被删除"这种漂移一条都修不掉，反而制造
"这些文档是准的"的错觉。

## 目录

| 目录 | 内容 |
|---|---|
| `changes/` | 逐次改动记录，按日期命名，一次改动一篇 |
| `stages/` | 分阶段建设文档（stage2 ~ stage12），每阶段的目标与取舍 |
| `reports/` | 专项分析报告：基线失败分析、复跑发现、提示词修复等 |
| `learning/` | 项目最早期的学习笔记（phase1 ~ phase7） |
| `superpowers/` | 设计稿（`specs/`）与实施计划（`plans/`） |

根目录还有三份**总纲类**文档（不属于快照，会随代码更新）：

- `agent-eval-native.md` —— 当前测评入口、原生能力、结果字段与 CI 门禁
- `agent-eval.md` / `agent-eval-v2.md` —— 测评业务断言与题集说明
- `code-comment-policy.md` —— 源代码注释边界
- `memory-system.md` —— 记忆系统设计
- `context-engineering.md` —— 上下文预算、历史压缩与专家交接

## 2026-09-15 的目录重构

这次重构把源文件搬了位置。**那之前写的日期文档**用的是旧路径，对照关系如下。

### 源码

| 旧路径 | 新路径 |
|---|---|
| `src/starforge/cache.py` | `src/starforge/core/cache.py` |
| `src/starforge/store.py` | `src/starforge/core/store.py` |
| `src/starforge/textutil.py` | `src/starforge/core/textutil.py` |
| `src/starforge/exception_handlers.py` | `src/starforge/core/exception_handlers.py` |
| `src/starforge/almanac.py` | `src/starforge/sources/almanac.py` |
| `src/starforge/astronomy.py` | `src/starforge/sources/astronomy.py` |
| `src/starforge/nasa.py` | `src/starforge/sources/nasa.py` |
| `src/starforge/memory.py` | `src/starforge/sources/memory.py` |
| `src/starforge/agents.py` | `src/starforge/orchestration/agents.py` |
| `src/starforge/multiagent.py` | `src/starforge/orchestration/multiagent.py` |
| `src/starforge/config.py` | **不变** |
| `src/starforge/api.py` | **不变** |
| `src/starforge/tools/` `middleware/` `routers/` `schemas/` `eval/` | **不变** |

### 测试

原来全部平铺在 `tests/` 下，现在按被测对象分了六组：

| 分组 | 守什么 |
|---|---|
| `tests/memory/` | 记忆层（mem0 兼容、落库、来源、画像） |
| `tests/storage/` | 缓存与存储（Redis / 语义缓存 / Milvus / 会话） |
| `tests/eval/` | 测评框架（数据集、判定、打分） |
| `tests/agent/` | 编排与提示词（路由、专家装配、评审、安全、用量） |
| `tests/domain/` | 领域计算（天文、历法、搜索去重、文本、工具契约） |
| `tests/api/` | HTTP 层（鉴权中间件） |

### 运行时数据

| 旧位置 | 新位置 |
|---|---|
| `<根>/de421.bsp` | 不再放仓库 —— 改由 `skyfield-data` 依赖提供 |
| `<根>/starforge_memory.db` | `data/starforge_memory.db` |
| `<根>/logs/` | `data/logs/` |
| `<根>/eval-runs/` | `data/eval-runs/` |
| `src/starforge/eval/eval-runs/` | `data/eval-runs/`（已合并，不再写进源码包） |

`data/` 整个目录不入库，详见根目录 `.gitignore`。
