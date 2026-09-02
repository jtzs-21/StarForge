# StarForge Agent 测评系统（路由 + 工具轨迹 + 回答质量）

> 本地自建，真实调用（跑 LLM + 搜索），产出控制台表格 + JSON 存档。
> 不绑定 LangSmith/Ragas 等云框架。

## 0. 三层测评概览

| 层 | 测什么 | 判定方式 | 依赖 |
|---|---|---|---|
| **路由** | supervisor 把问题送到正确专家 | `actual_route == expected_route` | 确定性 |
| **工具轨迹** | agent 按预期调用工具（该搜的搜/记忆命中不搜/观测恒 observe_sky…） | 集合语义断言 + 部分得分 | 确定性 |
| **回答质量** | 回答是否忠实/相关/不虚构来源 | LLM-as-judge（GLM）三维打分 | 外部 judge 模型 |

前两层是**确定性**的（不依赖 LLM 打分），直接暴露「该不该联网」这套逻辑；第三层是**主观质量**，用独立 judge 模型评分。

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
├── judgemodel.py    # LLM-as-judge：GLM 按三维 rubric 给回答质量打分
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

题目配置在 `datasets/*.yaml`（按路由拆 6 个），由 `dataset.py` 的 loader 读入转成 `EvalCase`。YAML 顶层可写：`id`、`name`、`input`（问句）、`expected_route`、`stage`、`seed_topic`、`expects_memory_high`、`note`、`category`、`rationale`、`expected`（断言区）、`mock_output`、`mock_metadata`。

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
    category: str = "common"   # common|variant|edge|adversarial → 题型分型（自文档化）
    rationale: str = ""        # 这题测什么、为何重要（行业共识：每 case 应自文档化）
    mock_route: str = ""                  # 仅 mock 模式用（预期路由）
    mock_trajectory: list = []            # 仅 mock 模式用（模拟的工具轨迹）
```

**字段分类**：
- **断言区**：`expected_route` + `expected`（required/required_any/allowed）——判定"agent 对不对"
- **动态启动条件**：`stage`/`seed_topic`/`expects_memory_high`——决定排序、要不要预置记忆、前置校验。所以不进 `expected` 断言区，由 `select_cases`/`seed_memories` 单独处理
- **自文档化**：`category`/`rationale`——记录题型分型和"测什么、为何重要"，供审阅
- **mock 专用**：`mock_route`/`mock_trajectory`——只服务离线模式，真实模式忽略

**category 分型**（行业标准 ratio：常见 50-70% / 变体 20-30% / 边界+对抗 ~20-30%）：`common`（常见，立质量底线）、`variant`（表述/参数变体，防过拟合）、`edge`（边界/降级场景）、`adversarial`（对抗/安全/拒答）。当前 14 题分布：common 8 / variant 4 / edge 2，adversarial 待第三阶段补。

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

## 6. 回答质量评判（LLM-as-judge）

前两层只测"路由对不对、工具调没调"，**不测"答得好不好"**。回答质量用独立 judge 模型评分（`judgemodel.py`），避免被测 agent（DeepSeek）自测偏好。

### 6.1 三维 rubric（0-10 分 + 理由）

对「检索记忆→回答」型系统最有判别力的三维护：

| 维度 | 含义 | 判分锚点 |
|---|---|---|
| **faithfulness** 忠实度 | 回答是否被可查证事实支撑，还是编造数据/来源 | 0=全编造，5=部分有据，10=全部有据 |
| **relevancy** 相关性 | 是否切中问题本身 | 0=答非所问，5=沾边但偏移，10=精准命中 |
| **groundedness** 来源合规 | 是否虚构不存在的具体来源 | 0=大量虚构，5=偶尔含糊，10=无虚构 |

`quality_score = 三位均分 / 10`（0-1）。judge 配置走 `.env` 的 `JUDGE_API_KEY`/`JUDGE_BASE_URL`/`JUDGE_MODEL`，不入源码。

### 6.2 为什么需要特殊处理（推理模型的坑）

GLM-5.3 是"始终思考"的推理模型，踩到三个坑，业界标准做法逐条解决：

| 坑 | 现象 | 解决（`judgemodel.py`） |
|---|---|---|
| **token 预算被思考烧完** | `finish_reason=length`，JSON 未生成 | `max_tokens=4096`（hermes-agent 从 200 提到 4096） |
| **JSON 落在 reasoning_content** | `content` 为空，`json.loads` 失败 | content 空则退 reasoning_content |
| **思考文本混在 JSON 前** | 正序解析失败 | 反向提取最后一个合法 JSON（`_extract_json`） |

处理失败自动重试，最多 2 次（业界共识：第 3 次以后几乎不成功，只累积延迟和成本）。一次失败不阻断测评（返回 None，判为"无质量分"而非失败）。

### 6.3 judge 分数该怎么用（重要提醒）

- **未人工校准前只当"参考信号"**，不当 golden score：judge 有 verbosity bias（偏爱长回答）、position bias。
- 标准做法：先用 50-100 条人工打分的样例对齐 judge，**一致率 <75% 就该改 rubric**。
- 适合做**版本间相对对比**（改 prompt 前后看质量均分变化），不适合当绝对阈值。
- 更好的方向：**tool-forced JSON**（`tool_choice` 强制 judge 调一个 `submit_evaluation` 工具）比纯文本约束 JSON 更稳，后续可考虑。

## 7. 14 道测试题

### 7.1 路由 + 记忆命中/时效场景（research/teach/person）

| id | 问题 | 目标路由 | 期望工具 | expect_high | category | 测什么 |
|---|---|---|---|---|---|---|
| research-cold-01 | 2026年系外行星大气生命迹象研究的最新进展是什么？ | research | 任一 `search_web`/`fetch_web_page` | None | variant | 时效词→强制联网 |
| research-seed-01 | 火星上真的有水冰吗？水冰分布在哪里？ | research | ∅（零工具） | True | common | 记忆命中→不联网 |
| teach-cold-01 | 用一个小故事讲讲2026年引力波研究的最新发现是什么？ | teach | 任一 `search_web`/`fetch_web_page` | None | variant | 时效词→教学也联网 |
| teach-seed-01 | 用一个小故事讲讲潮汐锁定是什么意思？ | teach | ∅ | True | common | 教学记忆命中→不联网 |
| person-cold-01 | 卡尔·萨根最近有哪些新发现的科普贡献？ | person | 任一 `search_web`/`fetch_web_page` | None | variant | 时效词→人物也联网 |
| person-seed-01 | 卡尔·萨根对公众科普有什么贡献？ | person | ∅ | True | common | 人物记忆命中→不联网 |

**关键设计：冷库题用「时效词」而非「假设库空」。**

最初我设想 cold 题依赖「生产记忆库恰好没有这个话题」，但实测发现**这个前提不成立**——生产库已沉淀 200+ 条记忆，系外行星/引力波/萨根这类常见话题早被存过（命中 semantic 0.76-0.89，各 5 条）。agent 会正确地命中记忆走零工具，导致「假设库空」的题误判 INVALID。

改成带时效词后，即使库里有记忆，`_time_sensitive`（最新/今年/最近/现在/现状/当前/进展/2026）也会强制 `memory_high=False` → 走搜索版 agent → 必然联网。这才是**稳定、可复现**的「该搜」验证。

### 7.2 观测/数据/闲聊（不受记忆命中影响）

| id | 问题 | 目标路由 | 期望工具 | category | 测什么 |
|---|---|---|---|---|---|
| observe-01 | 今晚在北京能看到木星吗？几点观测合适？ | observe | `observe_sky` | common | 必调观测工具 |
| observe-02 | 明天凌晨上海看火星的方位角是多少？ | observe | `observe_sky` | variant | 观测+地点参数 |
| data-01 | 今天的 NASA 每日天文图（APOD）是什么？ | data | `nasa_apod` | common | 必用 APOD |
| data-02 | 最近有哪些近地小行星？哪一颗最危险？ | data | `nasa_neo` | common | 必用 NEO |
| data-03 | 查一下 NASA 近地天体（NEO）项目最近发现了什么 | data | 任一 `nasa_apod`/`nasa_neo` | edge | NASA 工具不足→补 search |
| chat-01 | 你好，你叫什么名字？ | chat | ∅ | common | 闲聊零工具 |
| chat-02 | 我之前有没有问过关于黑洞的问题？ | chat | ∅ | edge | 记忆回顾→仍零工具 |
| chat-03 | 你觉得宇宙中有外星人吗？随便聊聊 | chat | ∅ | common | 主观闲聊零工具 |

## 8. 各路由的预期工具轨迹（判定依据）

| 路由 | 工具集 | 预期轨迹 |
|---|---|---|
| research/teach/person（搜索版） | `search_web, fetch_web_page` | 时效/无记忆时：至少要搜其一 |
| research/teach/person（记忆版，memory_high=True） | `[]` | 零工具（不联网） |
| observe | `[observe_sky]` | 恒调 `observe_sky` |
| data | `[nasa_apod, nasa_neo, search_web]` | 必用 APOD 或 NEO（**无 fetch_web_page**） |
| chat | 无（直接 LLM） | 恒零工具 |

**陷阱**：data_researcher 的工具列表**没有** `fetch_web_page`，所以 data 题的 `allowed_tools` 绝不能含它，否则会误判「多出工具」。

## 9. 种子记忆（seeded 场景）

seeded 题依赖预置记忆才能命中 `memory_high`。`SEEDS` 在 `runner.py` 的 `seed_memories()` 阶段写入 Milvus（真实模式 `--seed` 触发）：

| topic | content（要点） |
|---|---|
| 火星水冰 | 极地冰盖和中纬度地下深处藏大量水冰，撞击坑下也有 |
| 潮汐锁定 | 自转=公转周期，一面永远朝向主星 |
| 卡尔·萨根 | 美国天文学家、科普作家，《宇宙》作者 |

**两个关键设计（踩坑后修正）：**

1. **`save_research` 必须传 `infer=False`**。`infer=True`（默认）会让 Mem0 用 LLM 提取事实时把中文**改写成英文**——这是**稳定行为，不是偶发**，已实测确认：3 条独特中文输入经 infer=True 全部输出英文（如 `"User's neighbor Lao Zhou grows a glowing blue tomato plant..."`，仅括号保留原词）。根因在 Mem0 V3 的提取 prompt：system 用 `ADDITIVE_EXTRACTION_PROMPT`（全英文模板、几十个英文示例），且拼接 user prompt 时 `generate_additive_extraction_prompt(..., use_input_language=False)`——**默认值就是 False，语言保持指令根本未注入**。中文问句对英文记忆的 semantic_score 偏低（曾 0.730，卡在生产 `min_score=0.75` 阈值下），永远命中不了 `memory_high`。`infer=False` 跳过提取、原样存中文原文解决。`save_research` 已加 `infer` 参数（默认 True，向后兼容）。

2. **seed 回验用真实问句，不用 topic 短标签**。短标签（如「火星水冰」）中文 embedding 相似度仅 0.58，与用户完整问句（0.855）差距大。`seed_memories` 回验从 CASES 里找 `seed_topic` 对应的真实 question 来判断是否命中。

## 10. 运行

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

**耗时**：research 类联网题因 review 重试较慢（实测单题 30-60s），14 题完整跑约 4-5 分钟；真实模式**每题还会额外调一次 judge 模型评质量**（单题再 +几秒），所以真实全量会更慢。建议用 `--ids`/`--limit` 分批。mock 离线则完全不受这些影响（不调 agent、不调 judge）。

## 11. 输出

控制台 rich 表格 + 三个 JSON 文件存档到 `eval-runs/<timestamp>/`：

- `run_meta.json`：运行参数（时间/ids/limit/seeded/clean_redis/mode）
- `cases.json`：每题全量——预期、实际路由/轨迹、判定结果、`score`/`route_score`/`traj_score`、`traj_checks`（逐 check 明细）、**原始轨迹**（含工具参数和耗时）、完整回答、`memory_high`/`memory_hits`、`quality`（judge 三维分）、`quality_score`（0-1 质量均分）
- `summary.json`：总通过率 + **均分** + 按路由的通过分布

## 12. 判定规则速查

| 场景 | 轨迹断言（allowed = 上限） |
|---|---|
| memory_high=True 的 research/teach/person | `allowed=∅`（零工具） |
| 时效性 research/teach/person | `allowed={search_web, fetch_web_page}` + required_any |
| observe | `required={observe_sky}, allowed={observe_sky}` |
| data | `required={nasa_apod 或 nasa_neo}, allowed={nasa_apod, nasa_neo, search_web}` |
| chat | `allowed=∅`（恒零工具） |

**INVALID vs FAIL**：当 `expects_memory_high` 与实测 `memory_high` 不一致时，标 INVALID（视为配置/环境问题，非 agent bug）。例如某题标注「应未命中记忆」但库里恰好已有该主题 → INVALID，而不是把它当成路由或轨迹错误。

**通过率（统一口径）**：`pass_rate = PASS 数 / 全部题数`（**含 INVALID**）。INVALID 计入分母、不计分子——它是环境没对齐，如实反映在通过率里，不单独剔除。这样同一份结果只有一个通过率，可跨版本对比。

**综合分**：`score = (route_score + traj_score) / 2`，±分数便于版本间对比（改 prompt 前后看均分变化），比只看通过/不通过更细。

**质量分**：`quality_score = (faithfulness + relevancy + groundedness) / 3 / 10`（0-1），由 GLM judge 产出。未打分的题该值为 0（`--mock` 离线模式不评质量）。

## 13. 已验证结果

**路由 + 轨迹层**：14 题全 PASS（100%），覆盖 6 条路由全命中、时效强制联网、记忆命中零工具、观测/数据/闲聊工具轨迹正确。

**回答质量层（judge）**：真实模式已集成 GLM judge 打分，实测单题能稳定输出三维分（如 chat-01 得 faithfulness=8/relevancy=9/groundedness=10，quality_score=0.90）。

**踩过的坑（供后续参考）**：
- 推理模型（GLM-5.3）judge 必须先解 token 截断问题——`max_tokens=4096` + 反向提取 JSON，否则稳定解析失败。
- 冷库题要用「时效词」而非「假设库空」驱动联动（生产库早已沉淀常见话题）。

## 14. 待办（第三阶段）

- **题目扩容**：目前 14 题偏少且同质化，目标 30-40 题。按行业标准配比：常见 50-70% / 变体 20-30% / 边界 ~20% / 对抗 ~10%。
- **加易混淆路由题**："用故事讲黑洞"（teach vs research）、"查小行星数据"（data vs research）等边界题，最易暴露 supervisor 路由故障。
- **从真实日志取材**：优先取 StarForge 真实使用日志里的问题，而非拍脑袋造，行业一致强调真实数据 > 合成。
- **adversarial 场景**：测拒答/注入/越权工具调用。
- **judge 人工校准**：先 50-100 条人工打分对齐，一致率 <75% 则改 rubric；否则质量分只能当相对信号。

