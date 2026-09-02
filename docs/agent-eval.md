# StarForge Agent 测评系统（路由 + 工具轨迹）

> 第一版：本地自建，真实调用（跑 LLM + 搜索），产出控制台表格 + JSON 存档。
> 不绑定 LangSmith/Ragas 等云框架。

## 1. 为什么做测评

StarForge 有一套复杂的「路由 + 记忆判定 + 工具调用」逻辑，但此前没有自动化验证：

- **超管路由**：supervisor 用 LLM 把问题分类到 6 个专家（research/teach/person/observe/data/chat）
- **记忆判定**：`memory_high` 决定用「记忆版 agent（零工具、不联网）」还是「搜索版 agent（联网）」
- **工具枚举**：观测恒调 `observe_sky`，数据恒调 NASA 工具，闲聊恒零工具

之前每次改动（比如调 `memory_high` 阈值、改搜索决策提示词、加时效词强制联网）只能靠**手工发问 + 看日志**判断对错，无法量化、无法回归。这套测评系统把它变成可重复、可对比、可挂 CI 的验证。

## 2. 测评两层

| 层 | 测什么 | 判定方式 |
|---|---|---|
| **路由** | supervisor 把问题送到正确专家 | `actual_route == expected_route` |
| **工具轨迹** | agent 按预期调用工具（该搜的搜/记忆命中不搜/观测恒 observe_sky…） | 集合语义断言 |

只做这两层的原因：它们最客观、不依赖 LLM 打分，且直接暴露「该不该联网」这一整套逻辑是否正常。回答质量（faithfulness 等）和记忆沉淀质量留待后续版本。

## 3. 目录结构

```
src/starforge/eval/
├── __init__.py      # 包标记
├── dataset.py       # EvalCase dataclass + loader(读 YAML→EvalCase) + SEEDS(3) + 排序器
├── datasets/        # 按路由拆的 6 个 YAML（research/teach/person/observe/data/chat）
├── judge.py         # 判定：路由/轨迹 verdict + 部分得分 + 逐 check 明细
├── runner.py        # EvalRunner：mock 离线 / real 真实 双模式 + seed_memories
├── run.py           # CLI 入口：选题/清缓存/预置种子→跑→写 JSON；--mock 离线
├── report.py        # rich 控制台表格 + 汇总 + 逐 check 明细 + EvalReport 聚合
└── eval-runs/       # 运行产物存档（已 gitignore）
    └── <timestamp>/
        ├── run_meta.json      # 运行参数/时间
        ├── cases.json         # 每题全量（预期/实际/判定/score/checks/原始轨迹/回答/耗时）
        └── summary.json       # 汇总（总通过率 + 均分 + 按路由分布）
```

## 4. EvalCase 字段

题目配置在 `datasets/*.yaml`（按路由拆 6 个），由 `dataset.py` 的 loader 读入转成 `EvalCase`。YAML 顶层可写：`id`、`name`、`input`（问句）、`expected_route`、`stage`、`seed_topic`、`expects_memory_high`、`note`、`expected`（断言区）、`mock_output`、`mock_metadata`。

```python
@dataclass(frozen=True)
class EvalCase:
    id: str                 # 形如 "research-cold-01"
    question: str           # 真实发问（= YAML 的 input）
    expected_route: str     # research|teach|person|observe|data|chat
    required_tools: frozenset[str]   # 必须【全部】出现 ≥1 次
    required_any: frozenset[str]     # 【至少】出现其一；空=不启用
    allowed_tools: frozenset[str]    # 实际必须 ⊆ 该集合；空=零工具
    stage: str = "neutral"  # cold|neutral|seeded → 决定排序
    seed_topic: str = ""    # stage=seeded 时预置记忆主题
    expects_memory_high: bool | None = None  # True=应命中；False=应未命中；None=不关心
    note: str = ""
    mock_route: str = ""                  # 仅 mock 模式用（预期路由）
    mock_trajectory: list = []            # 仅 mock 模式用（模拟的工具轨迹）
```

**字段分类**：`expected_route` + `expected` 区（required/required_any/allowed）是**断言**；`stage`/`seed_topic`/`expects_memory_high` 是**动态启动条件**（决定排序、要不要预置记忆、前置校验）——所以它们不进 `expected` 断言区，而由 `dataset.py` 的 `select_cases`/`seed_memories` 单独处理。`mock_route`/`mock_trajectory` 只服务 mock 离线模式。

一个 YAML 题目的完整示例（research.yaml）：
```yaml
- id: "research-cold-01"
  name: "系外行星生命迹象——时效词强制联网"
  input: "2026年系外行星大气生命迹象研究的最新进展是什么？"
  expected_route: "research"
  stage: "cold"
  expects_memory_high: null
  note: "时效词→记忆命中也强制联网"
  expected:
    required_any: ["search_web", "fetch_web_page"]
    allowed_tools: ["search_web", "fetch_web_page"]
  mock_output: "（模拟调研报告）"
  mock_metadata:
    route: "research"
    raw_trajectory: [["search_web", {"query": "2026系外行星生命迹象"}, 0.1]]
```

## 5. 轨迹判定：集合语义（不是精确顺序）

**为什么不用「精确顺序」断言？** LLM 的真实行为有这些不确定性：

- 搜索次数 1~6 次不定（受 `SEARCH_LIMIT=6` 上限）
- review 重试会回溯到 researcher 重新搜索
- `fetch_web_page` 是**可选**动作（摘要不够才抓原文），不一定调用

所以用集合语义，用 `required / required_any / allowed` 三个断言解耦「必须出现哪些」和「不得多出哪些」：

```
pass ⇔ required_tools ⊆ names
     ∧ (required_any == ∅ 或 required_any ∩ names ≠ ∅)
     ∧ names ⊆ allowed_tools
```

其中 `names` 是实际工具名集合，**已剔除** `memory_save`/`memory_search`（这两个只有后台的记忆创建/更新线程会调，与专家回答策略无关，留着会污染判定）。

**部分得分（仿 sh-agent）**：每条断言记一个独立 check，`score = 通过项数 / 总项数`，`passed` 只有当所有 check 全过才为真。这样能看出"错了几项"而非只有全对全错：

- `research` 题：`required_any`（该搜没搜）一项 + 多出的 `forbidden` 工具（超出 allowed）各一项
- `observe` 题：`required:observe_sky` 一项（没调观测工具则置 0）
- `chat`/`seeded`（零工具）题：一条 `zero_tools` check（不允许任何工具）

`evaluate_trajectory` 无任何 check 时 score=1.0、passed=True。综合分 `score = (route_score + traj_score) / 2`。

## 6. 14 道测试题

### 6.1 路由 + 记忆命中/时效场景（research/teach/person）

| id | 问题 | 目标路由 | 期望工具 | expect_high | 测什么 |
|---|---|---|---|---|---|
| research-cold-01 | 2026年系外行星大气生命迹象研究的最新进展是什么？ | research | 任一 `search_web`/`fetch_web_page` | None | 时效词→强制联网 |
| research-seed-01 | 火星上真的有水冰吗？水冰分布在哪里？ | research | ∅（零工具） | True | 记忆命中→不联网 |
| teach-cold-01 | 用一个小故事讲讲2026年引力波研究的最新发现是什么？ | teach | 任一 `search_web`/`fetch_web_page` | None | 时效词→教学也联网 |
| teach-seed-01 | 用一个小故事讲讲潮汐锁定是什么意思？ | teach | ∅ | True | 教学记忆命中→不联网 |
| person-cold-01 | 卡尔·萨根最近有哪些新发现的科普贡献？ | person | 任一 `search_web`/`fetch_web_page` | None | 时效词→人物也联网 |
| person-seed-01 | 卡尔·萨根对公众科普有什么贡献？ | person | ∅ | True | 人物记忆命中→不联网 |

**关键设计：冷库题用「时效词」而非「假设库空」。**

最初我设想 cold 题依赖「生产记忆库恰好没有这个话题」，但实测发现**这个前提不成立**——生产库已沉淀 200+ 条记忆，系外行星/引力波/萨根这类常见话题早被存过（命中 semantic 0.76-0.89，各 5 条）。agent 会正确地命中记忆走零工具，导致「假设库空」的题误判 INVALID。

改成带时效词后，即使库里有记忆，`_time_sensitive`（最新/今年/最近/现在/现状/当前/进展/2026）也会强制 `memory_high=False` → 走搜索版 agent → 必然联网。这才是**稳定、可复现**的「该搜」验证。

### 6.2 观测/数据/闲聊（不受记忆命中影响）

| id | 问题 | 目标路由 | 期望工具 | 测什么 |
|---|---|---|---|---|
| observe-01 | 今晚在北京能看到木星吗？几点观测合适？ | observe | `observe_sky` | 必调观测工具 |
| observe-02 | 明天凌晨上海看火星的方位角是多少？ | observe | `observe_sky` | 观测+地点参数 |
| data-01 | 今天的 NASA 每日天文图（APOD）是什么？ | data | `nasa_apod` | 必用 APOD |
| data-02 | 最近有哪些近地小行星？哪一颗最危险？ | data | `nasa_neo` | 必用 NEO |
| data-03 | 查一下 NASA 近地天体（NEO）项目最近发现了什么 | data | 任一 `nasa_apod`/`nasa_neo` | NASA 工具不足→补 search |
| chat-01 | 你好，你叫什么名字？ | chat | ∅ | 闲聊零工具 |
| chat-02 | 我之前有没有问过关于黑洞的问题？ | chat | ∅ | 记忆回顾→仍零工具 |
| chat-03 | 你觉得宇宙中有外星人吗？随便聊聊 | chat | ∅ | 主观闲聊零工具 |

## 7. 各路由的预期工具轨迹（判定依据）

| 路由 | 工具集 | 预期轨迹 |
|---|---|---|
| research/teach/person（搜索版） | `search_web, fetch_web_page` | 时效/无记忆时：至少要搜其一 |
| research/teach/person（记忆版，memory_high=True） | `[]` | 零工具（不联网） |
| observe | `[observe_sky]` | 恒调 `observe_sky` |
| data | `[nasa_apod, nasa_neo, search_web]` | 必用 APOD 或 NEO（**无 fetch_web_page**） |
| chat | 无（直接 LLM） | 恒零工具 |

**陷阱**：data_researcher 的工具列表**没有** `fetch_web_page`，所以 data 题的 `allowed_tools` 绝不能含它，否则会误判「多出工具」。

## 8. 种子记忆（seeded 场景）

seeded 题依赖预置记忆才能命中 `memory_high`。`SEEDS` 在 `runner.py` 的 `seed_memories()` 阶段写入 Milvus（真实模式 `--seed` 触发）：

| topic | content（要点） |
|---|---|
| 火星水冰 | 极地冰盖和中纬度地下深处藏大量水冰，撞击坑下也有 |
| 潮汐锁定 | 自转=公转周期，一面永远朝向主星 |
| 卡尔·萨根 | 美国天文学家、科普作家，《宇宙》作者 |

**两个关键设计（踩坑后修正）：**

1. **`save_research` 必须传 `infer=False`**。`infer=True`（默认）会让 Mem0 用 LLM 提取事实时把中文**改写成英文**——这是**稳定行为，不是偶发**，已实测确认：3 条独特中文输入经 infer=True 全部输出英文（如 `"User's neighbor Lao Zhou grows a glowing blue tomato plant..."`，仅括号保留原词）。根因在 Mem0 V3 的提取 prompt：system 用 `ADDITIVE_EXTRACTION_PROMPT`（全英文模板、几十个英文示例），且拼接 user prompt 时 `generate_additive_extraction_prompt(..., use_input_language=False)`——**默认值就是 False，语言保持指令根本未注入**。中文问句对英文记忆的 semantic_score 偏低（曾 0.730，卡在生产 `min_score=0.75` 阈值下），永远命中不了 `memory_high`。`infer=False` 跳过提取、原样存中文原文解决。`save_research` 已加 `infer` 参数（默认 True，向后兼容）。

2. **seed 回验用真实问句，不用 topic 短标签**。短标签（如「火星水冰」）中文 embedding 相似度仅 0.58，与用户完整问句（0.855）差距大。`seed_memories` 回验从 CASES 里找 `seed_topic` 对应的真实 question 来判断是否命中。

## 9. 运行

```bash
# 离线验证判定引擎（mock：不触网不碰 LLM，秒级）——改数据集/Judge 后先跑这个
.venv/Scripts/python.exe -m starforge.eval.run --mock

# 完整 14 题（先预置种子记忆 + 清缓存，真实调用）
.venv/Scripts/python.exe -m starforge.eval.run --seed --clean-redis

# 只跑某几题（调试）
.venv/Scripts/python.exe -m starforge.eval.run --ids observe-01,data-01

# 只跑前 N 题
.venv/Scripts/python.exe -m starforge.eval.run --limit 5

# 自定义存档目录 + 逐 check 明细
.venv/Scripts/python.exe -m starforge.eval.run --out my-run --detail
```

CLI 参数：`--mock`（离线模式，不触网，秒级验证框架）、`--detail`（额外打印逐 check 明细）、`--ids`（逗号分隔子集）、`--limit`（前 N 题）、`--seed`（预置种子，仅真实模式）、`--clean-redis`（清 qa/semantic/mem 缓存，仅真实模式）、`--out`（存档目录）。

**`--mock` 为什么有用**：真实模式跑一次 4-5 分钟且烧 token；mock 用每个 case 的 `mock_output`/`mock_metadata` 走同一套 judge 逻辑，不联网，几秒出结果。这样改数据集或 Judge 后，能**先确认"是判定逻辑错了还是模型行为错了"**——mock 全过说明框架对，再跑真实模式看模型。

**`--seed`/`--clean-redis` 为什么必要**：`--seed` 预置种子记忆（seeded 题依赖）；`--clean-redis` 清缓存防「备忘录化」——某题 L2 命中会写回 L1 问答缓存，下次同题 L1 直接命中（`memory_high` 固定 0.8）会变现零工具；L3 搜索语义缓存命中会让 agent「见已有资料」不再调 `search_web`（轨迹判空）。不清缓存会导致跨运行结果漂移。

**耗时**：research 类联网题因 review 重试较慢（实测单题 30-60s），14 题完整跑约 4-5 分钟。建议用 `--ids`/`--limit` 分批。

## 10. 输出

控制台 rich 表格 + 三个 JSON 文件存档到 `eval-runs/<timestamp>/`：

- `run_meta.json`：运行参数（时间/ids/limit/seeded/clean_redis/mode）
- `cases.json`：每题全量——预期、实际路由/轨迹、判定结果、`score`/`route_score`/`traj_score`、`traj_checks`（逐 check 明细）、**原始轨迹**（含工具参数和耗时）、完整回答、`memory_high`/`memory_hits`
- `summary.json`：总通过率 + **均分** + 按路由的通过分布

## 11. 判定规则速查

| 场景 | 轨迹断言（allowed = 上限） |
|---|---|
| memory_high=True 的 research/teach/person | `allowed=∅`（零工具） |
| 时效性 research/teach/person | `allowed={search_web, fetch_web_page}` + required_any |
| observe | `required={observe_sky}, allowed={observe_sky}` |
| data | `required={nasa_apod 或 nasa_neo}, allowed={nasa_apod, nasa_neo, search_web}` |
| chat | `allowed=∅`（恒零工具） |

**INVALID vs FAIL**：当 `expects_memory_high` 与实测 `memory_high` 不一致时，标 INVALID（视为配置/环境问题，非 agent bug）。例如某题标注「应未命中记忆」但库里恰好已有该主题 → INVALID，而不是把它当成路由或轨迹错误。INVALID 不计入通过率，也不当作失败。

**综合分**：`score = (route_score + traj_score) / 2`，±分数便于版本间对比（改 prompt 前后看均分变化），比只看通过/不通过更细。

## 12. 已验证结果（2026-09-01 首次完整跑）

14 题全 PASS（100%），覆盖：6 条路由全命中、时效强制联网、记忆命中零工具、观测/数据/闲聊工具轨迹正确。
