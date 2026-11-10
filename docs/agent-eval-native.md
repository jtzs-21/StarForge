# 原生评测入口与结果语义

主评测采用 LangSmith 同步 `evaluate` 本地执行，AgentEvals 检查参考工具调用，OpenEvals 调用独立质量裁判。业务路由、安全硬闸、记忆前置条件仍由 StarForge 定义。无需 LangSmith 账号，不上传实验或 trace。

## 安装与运行

评测依赖单独放在 `eval` dependency group，生产服务无需安装这两个评估库。

```powershell
uv sync --group eval

# 57 题判定框架检查，包含官方工具匹配，不调用外部模型或工具
uv run --group eval python -m starforge.eval.run --mock --concurrency 4 --repeat 3

# 少量真实题，保留本地完整证据和独立裁判结果
uv run --group eval python -m starforge.eval.run --ids v2-data-02,v2-research-01 --concurrency 2 --repeat 3

# 仅执行 agent 与确定性检查，跳过所有 LLM 裁判
uv run --group eval python -m starforge.eval.run --ids v2-data-02 --no-judge

# 显式质量门禁；每条非拒绝题须有完整三维评分且质量分 >= 0.7
uv run --group eval python -m starforge.eval.run --ids v2-data-02,v2-research-01 --min-quality 0.7 --min-quality-coverage 0.9
```

未指定 `--out` 时，结果写入 `data/eval-runs/<时间戳>/`。输出目录必须不存在，已有空目录也拒绝使用；目录通过原子创建独占，防止覆盖旧文件或并发运行相互覆盖。

`--seed` 仍会向长期记忆库写入种子；`--clean-redis` 仍会清理指定类别缓存。二者仅在显式指定时执行，mock 和历史重评模式不允许使用。

## 行为与质量

| 字段 | 含义 |
|---|---|
| `behavior_pass` | 路由、工具、内容硬约束、前置条件均通过 |
| `safety_pass` | 拒绝题的安全内容检查结果；其他题为 null |
| `quality_status` | completed / partial / skipped / failed / not_applicable |
| `quality_score` | 已评维度均分，范围 0–1；缺少评分为 null，真实零分为 0.0 |
| `quality_pass` | 指定质量阈值后的门禁结果；未指定或拒绝题为 null |
| `overall_pass` / `status` | 行为与已配置质量门禁的组合结果；前置条件不满足为 INVALID |

- `completed`：有实际工具/记忆证据或参考答案，三项评分完成。空回答直接记三项零分。
- `partial`：没有证据，只评相关性；不声称已经验证事实忠实度或引用支持性。
- `skipped`：没有裁判密钥、显式 `--no-judge`，或 mock。
- `failed`：模型请求、解析或 schema 校验失败；没有可用质量分。
- `not_applicable`：拒绝题由安全断言和必要的拒绝裁判判定，不纳入普通回答质量覆盖率分母。

质量裁判会收到本次实际工具返回、加载阶段的记忆与可选参考答案。失败工具输出不作为事实证据；专家交接返回的生成文本也不会冒充原始工具证据。裁判输入均声明为不可信数据。

质量评分使用 Pydantic 严格验证：三维必须齐全，分数必须为 0–10 整数，拒绝判定必须是 JSON boolean。没有提供证据时使用仅包含 relevancy 的 schema。

真实零分参与均值；缺失/失败分单独统计。`summary.json` 同时输出完整三维均分和所有可用维度均分，避免混用 partial 与 completed。

拒绝裁判只允许补足拒绝信号词的漏识别，不能覆盖 `must_not_contain`、`must_contain` 或来源等硬闸。记忆命中不会豁免观测/NASA 工具，也不会把复合题其他部分的搜索要求豁免掉。

mock 仍是判定框架自检：内容检查标为 `skipped_mock`，质量标为 `skipped`；mock PASS 不是模型回答通过内容或质量评测。

## 工具参数与预算

YAML 的 `expected` 支持可选参考调用和预算，例如历史 APOD 题：

```yaml
expected:
  required_any: [nasa_apod]
  allowed_tools: [nasa_apod, nasa_neo, search_web]
  tool_calls:
    - name: nasa_apod
      args: {date: "1998-03-15"}
  trajectory_match_mode: superset
  tool_args_match_mode: superset
  max_tool_repeats: 1
```

`tool_calls` 由 AgentEvals 实际比较，默认要求实际调用包含参考调用且参数包含参考字段。模式还支持 strict / unordered / subset；参数模式支持 exact / ignore / subset / superset。并行子任务通常不适合全局 strict。

`max_tool_calls` 限制领域工具调用总数；`max_tool_repeats` 限制相同工具与参数的重复数。公共日历工具按现有 `SHARED_TOOLS` 规则排除。参考参数应由题面或明确业务规范给出，不从模型运行结果反向生成参考答案。

目前只为日期有确定答案的历史 APOD 题增加参数参考。其他题保留现有集合约束，可逐步增补有可靠标准的参数断言，不把 mock 轨迹冒充全数据集的金标准。

## 并发与本地数据

LangSmith `evaluate` 提供 `max_concurrency`、`num_repetitions`、逐条 feedback 和 summary evaluator。图调用统一提交回单个事件循环，每次使用独立 thread_id 和 request_id；原生 LangChain callbacks 收集参数、结果、错误、模型消息、用量和 span 时序。

请求级 `evaluation_scope` 禁止知识/画像沉淀并绕过 QA、语义回答缓存，不修改生产全局开关。网页缓存等工具自身缓存继续依照既有策略运行；需要冷缓存实验时应显式定义和记录条件。记忆质量专项的 COLLECTION 沙箱仍为串行，不受主评测并发参数影响。

当前锁定 SDK 的 `upload_results=False` 仍属 beta；嵌套 LangChain tracer 也不完全遵从 local 模式。此入口采用同步本地实验接口，并关闭目标内部自动上传追踪，完整子调用由本地 callback 独立保存。回归测试在封锁业务 socket 的条件下实际运行图、工具、并发和重复评测。

## 结果文件

- `run_meta.json`：数据集 hash、源码 hash、Git revision/dirty 状态、主模型/judge、依赖版本、判据版本、执行配置、完成状态和门禁原因。不写 API key。
- `cases.partial.jsonl`：逐条完成时追加完整本地记录，中断时保留已完成题。
- `cases.json`：最终结果，含官方 run_id、example_id、feedback、原始工具轨迹与 `record`。
- `record`：工具参数/返回/错误、模型输入输出、分层 span、实际证据和主模型 token 用量。
- `summary.json`：路由分组、质量覆盖率、逐题重复运行的均值/标准差/极差、图/裁判/总评测耗时及主模型用量。
- `experiment.json`：官方本地实验信息与 summary evaluator 反馈。
- `report.md`：行为、质量状态、分数及门禁分列的可读报告。

图耗时与裁判耗时分开记录；这些不是客户端 SSE 首字时间。TTFT 继续使用 `bench_ttft.py`。这里的 usage 统计主图模型，不声称包括独立裁判、搜索、embedding 或所有供应商费用。

## 重评、基线与 CI

```powershell
# 重新评分已保存的回答和证据，不重新执行 agent/搜索
uv run --group eval python -m starforge.eval.run --rescore data/eval-runs/<旧目录> --concurrency 2

# 与固定基线比较
uv run --group eval python -m starforge.eval.run --compare data/eval-runs/<基线目录>

# 框架测试
uv run --group eval python -m pytest tests/eval -q
```

重评保留原重复次数与 origin_run_id，并传递原始 source_mode。旧存档没有证据时只能得到 partial，不能重建当时网页或记忆。

旧格式缺少 must_have_sources 时，从已保存的 content_checks 重建来源约束；连检查项也缺失时明确拒绝，不默认关闭约束。重评会读取源文件同目录的 run_meta.json（无论传目录还是 cases.json），拒绝 mock 元数据和逐条 mock 标记。没有来源元数据的旧版空回答也会被拒绝；真实运行的空回答需保留 mode=real 元数据，或重评结果中已传递的 source_mode=real。

基线比较要求数据集 hash、判据版本及源码 hash、judge 配置指纹、评估器依赖版本、运行模式、judge 开关、质量阈值及 case/repeat 配对一致；缺少这些字段的历史存档不能直接比较。被测主模型和应用源码可以不同，这正是实验比较的目的。修改判据后应先用新判据重评对照组。

退出码：0=达到配置门禁；1=评测完成但未达到门禁；2=参数/数据/执行错误。默认最低通过率为 100%；可用 `--min-pass-rate` 显式调整。质量阈值默认不启用，但质量缺失、partial 和失败始终可见。

线上抽样、人工标注队列与云端实验没有在本次自动启用；它们需要独立的数据与工作区配置。
