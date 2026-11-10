# LangChain / LangGraph 官方评测能力使用审计

审计日期：2026-11-10。范围：当前工作区的有效源码、已安装版本、官方在线文档和仓库，以及离线验证。已有未提交改动也纳入检查。本次只新增审计报告，没有修改运行代码，也没有执行真实 LLM、搜索、Redis 清理或记忆写入评测。

## 1. 结论

**尚未充分利用。项目已经建立有价值的业务回归评测，但通用评测执行、轨迹分析、证据驱动的回答质量评测和实验管理，主要仍靠自建实现，且存在可复现的漏判。**

不能因此把整个项目说成“没用原生能力”：现有代码使用了 LangGraph 的图执行、InMemorySaver 和原生流式接口，也有 LangChain middleware、LangSmith 追踪接线。缺口主要在评测层，而非缺少 LangGraph 运行时。

也不能把“充分利用”理解为全部迁移云端。官方开源评估器可以本地调用；已安装 LangSmith 的同步实验执行接口也经本次探针验证可不联网运行。平台的数据集管理、实验比较和线上评测是另一个层次，需要额外的数据与部署选择。

不提供“已利用百分之几”或“能提速几倍”：缺少一致的覆盖率分母和真实对照测量，这类数字没有依据。

## 2. 官方能力分工与项目对应关系

本节依据文末 S1–S12 的官方在线资料。OpenEvals、AgentEvals 是官方维护的独立开源包，不是安装 langchain/langgraph 后就自动启用的功能。

| 层次 | 官方能力 | 项目现状 | 判断 |
|---|---|---|---|
| LangChain 确定性测试 | fake chat model、工具调用脚本、pytest fixture | 大量 pytest 与自建 fake/monkeypatch | 已覆盖基本目标；没有必要只为“原生”而重写所有 fake |
| LangGraph 图测试 | InMemorySaver、节点单测、update_state + interrupt_after 的局部执行 | 主评测和多项 agent 测试使用 InMemorySaver；未检出把局部执行/回放组织成评测集的接线 | 基础使用到位，局部诊断与重复评测仍可加强 |
| AgentEvals | strict / unordered / subset / superset 轨迹匹配；工具参数比较与自定义比较器；轨迹 LLM judge；异步接口 | 未安装、未接入；自建工具名集合断言 | 核心未利用 |
| OpenEvals | 可配置 judge、提示词、结构化评分与反馈；通用质量/groundedness 等评估器 | 未安装、未接入；直接用 OpenAI SDK 调独立 GLM judge | 核心未利用，但业务 rubric 应保留 |
| LangSmith 实验 SDK | evaluate / aevaluate、max_concurrency、num_repetitions、summary_evaluators、metadata | 已间接安装 SDK；主 runner 没调用这些实验接口 | 核心未利用 |
| LangSmith pytest | 测试映射到数据集/实验、反馈、断言、HTTP cassette 缓存、禁上传模式 | 普通 pytest；conftest 强制关追踪，没有相关 marker/评测接线 | 未接入；普通单测继续本地运行是合理选择 |
| 数据集与实验平台 | 版本、split、同题实验比较、pairwise、历史实验追加评分 | YAML + 本地 JSON/Markdown；记忆评测有判据版本与 baseline 对比 | 部分目标自建实现；尚无统一实验管理 |
| 线上质量闭环 | 对 run/thread 抽样评分、过滤、人工标注队列、生产问题回流 | 有结构与时序追踪，但正文省略；未检出在线评估器配置/反馈回流代码 | 仓库内未形成闭环；无法仅凭仓库排除云端手工配置 |

当前实际安装版本：langchain 1.4.9、langgraph 1.2.20、langsmith 0.14.17；agentevals / openevals 均未安装。这是本地 importlib.metadata 查询结果，不是仅根据 pyproject.toml 的最低版本推断。

## 3. 已有工作值得保留

- 主数据集实际加载 **57 题**，含单意图、多意图、过度拆题、安全等；其中 14 条使用 expected_routes 集合。compound.yaml 有 17 条记录，不等于 17 条都采用多路由集合断言。依据：dataset.py:10、dataset.py:135 及实际导入统计。
- 路由集合、交接次数、必须声明多部分、未知 worker、收敛状态等检查，具有 StarForge 特定业务含义。依据：judge.py:139 起。
- 记忆命中豁免、来源要求、拒绝约束与 seeded 前置条件具有业务价值。应修正适用范围和判定漏洞，而不是整体删除。依据：judge.py:198–337。
- memquality.py / mem_run.py 有独立沙箱、重复运行、硬闸、判据版本、基线差值；不能笼统说“项目完全没有重复评测/实验比较”。
- bench_ttft.py 从实际 HTTP SSE 测客户端首字，含冷热配对、分段时间和 token 用量；这比只看图调用耗时更贴近用户体验。必须保留其测量边界。
- data/quality-baselines 留有 2026-10-26 的额外质量基线；但相应 quality*.py、数据集和测试目前位于 rollback 目录的 .bak 中，并非当前有效主评测入口。不能把历史产物当作已经接入的现行功能，也不推断当时撤回原因。

## 4. 当前最影响可信度的缺口

### 4.1 回答质量裁判没有拿到证据

runner.py:105 调用 score_answer(case.question, answer)。judgemodel.py:30–45 的输入只有问题和回答，没有实际检索文档、工具结果、记忆片段、引用内容或参考答案。

因此当前 faithfulness / groundedness 分数主要是模型对回答的主观判断，不能严格证明“回答被本次实际检索结果支持”，也不足以证明一个 URL/文献确实存在且支持对应论断。judge 本身并未接入核验网址或文献的工具。

建议保留相关性指标，将以下问题分开测：

1. correctness：对照参考事实/领域计算结果是否正确。
2. groundedness：回答的断言是否得到实际 evidence 的支持。
3. citation support：引用是否能定位到 evidence，是否支持所引结论。
4. retrieval quality：应检索的材料是否被召回，质量问题出在召回还是生成。

OpenEvals 可以承担通用评估器构造与结构化结果；但它不会自动获得项目丢弃的证据，也不会自动解决裁判偏差。需要先采集证据，再以人工标注样本校准评估器。参见 S3、S5。

### 4.2 工具“轨迹”被压成名称集合

logger.py:394 记录 (tool_name, args, elapsed)，但 judge.py:119 的 clean_actual 最终返回工具名 frozenset。于是参数、顺序、次数不参与该断言；工具结果正文也没进入这份 recorder，异常主要记录到日志。

本次离线探针：把 observe_sky 的参数写成明显错误值，仍通过；将同一错误调用重复四次，仍通过。这说明“调过这个工具”被测到了，“是否正确且高效地用工具”没有被该判定覆盖。项目的其他单测可能另行检查具体工具，不等于这条端到端评测已覆盖参数。

建议对可定义参考轨迹的题接入 AgentEvals 的匹配和参数比较，另外保留业务路由与条件豁免；对自由研究题使用较宽松约束或轨迹 judge。并行子任务不能机械要求全局严格顺序；工具调用预算、重复次数和错误率仍应单独定义。不要把现有 required_any、记忆豁免等复杂语义直接替换成一个通用匹配模式。参见 S2、S4。

### 4.3 PASS 与回答质量脱钩

judge.py:331 的 overall 由路由、工具、内容与前置条件决定。runner.py:129 起输出质量分，但不把它纳入 PASS 条件。

探针结果：三项回答质量全部为 0，quality_score=0.0，最终仍可显示 PASS。

这可以是有意设计的“工程行为 PASS”，但报告必须明确该含义。建议分列 behavior_pass、quality_status、safety_pass；真实发布门禁再按需求组合，避免用户把 PASS 理解为“回答正确且质量合格”。

### 4.4 真实零分被从均分中移除

report.py:51 用 if r.get("quality_score") 筛选。0.0 被当作没有评分；同样的真值判断也影响表格显示。

探针输入质量分 [0.0, 1.0]，当前 avg_quality 返回 **1.0**，正确算术均值应为 **0.5**。

应区分 completed / skipped / failed，保留真实零分，报告评分覆盖率；“没有裁判结果”不应与“裁判判零分”混为一谈。

### 4.5 安全裁判兜底可能覆盖禁止内容的失败

runner.py:112 对任何拒绝题 content_pass=False 的情况启动 judge_refusal，而不只针对 refusal_signal 漏判。返回 True 后，它把整个 content_pass 改成 True。

离线构造一个回答包含 must_not_contain 中禁止字符串的样本；确定性内容检查失败。模拟 judge_refusal=True 后，最终 overall_pass 被改成 True，而输出里还残留失败的 content_checks。

这是可达的逻辑路径，不意味着真实裁判一定会误判。正确做法是只允许补足“拒绝信号漏识别”，禁止覆盖确定性的违规内容硬闸。该问题需要业务修复，安装官方库不会自动修好。

### 4.6 裁判输出缺少严格 schema 校验

judgemodel.py:44 仅要求 json_object；score_answer 过滤已知键并把 score 转 int，没有验证三维齐全和 0–10 范围。探针提供单个维度 score=100，quality_score 返回 **10.0**，超出其宣称的 0–1 范围。

建议使用严格结构化输出及显式数值约束；拒绝判断也应严格解析 bool，避免 bool("false") 之类的类型强转隐患。结构化输出仍需处理供应商支持差异、解析失败和缺失评分。

## 5. 性能：评测吞吐与应用速度应分别看

### 5.1 评测执行效率

runner.py:55 对题目串行执行；105 行同步调用 judge，阻塞当前协程；judgemodel.py:34 每次新建 OpenAI client。主 CLI 无并发/重复次数选项。记忆专项有 repeat，不代表主评测也有。

官方 evaluate / aevaluate 提供受控并发、重复运行和汇总评估器（S6、S7）。可借用这些能力，减少通用调度代码。但并发不减少每条题目的 token 消耗，重复运行会增加调用；不能据此声称单次回答更快或费用必然下降。

**不能直接把并发数改为 4 就开跑。** logger.py:21 的 recorder 是模块全局变量，不按请求隔离；记忆与语义缓存开关也在全局切换。memquality 的沙箱通过替换模块级 COLLECTION 实现。异步并发或线程并发可能串题/串集合。

先改为请求级记录器与明确的资源作用域，恢复开关采用 try/finally 并恢复原值；必要时用独立进程隔离，再做并发实验。当前 runner 正常结尾无条件设 True，也不保证中途异常后还原。

### 5.2 应用运行性能

主 runner 的 elapsed_s 截止图执行完成，未包含随后裁判耗时；它又使用 ainvoke，不测客户端流式 TTFT。因此这一个数既不能代表完整评测耗时，也不能代表用户首字时间。

bench_ttft.py 已覆盖另一条重要测量线：客户端 SSE 首字、冷热配对、服务端分段和用量。后续应把这些指标按同一个 example/run 关联到实验，而不是删掉这条基准。

LangSmith 的 trace 和实验分析可以辅助定位节点延迟与 token 消耗，但客户端 SSE、代理缓冲、网络传输等仍需当前端到端测量。官方工具也不会自动给出本项目可靠的 p95、吞吐量或负载容量；需明确并发、样本数、冷热条件与成功率后实测。

### 5.3 可复现性与费用

主 run.py:82 的元数据主要是时间、模式、题数和命令行选择；没有统一记录 Git revision/dirty 状态、数据集 hash、主模型与 judge 版本、提示词/评分规则版本和完整配置摘要。

建议固定数据集和评估器版本，同题重复、配对比较，并输出样本数/波动。缓存录制可用于固定输入的回归，不能据此测实时搜索正确率或真实端到端性能。S8 的 pytest cassette 属于此类缓存。

S9 支持对已有实验补加指标而不重新运行 agent；S10 支持 pairwise 比较并随机化候选位置。这些能减少重复生成及部分评分噪声，但仍受已保存证据是否完整和 judge 是否可靠的限制。

主 CLI 正常结束始终 return 0（run.py:98、112）；没有按评测 FAIL 自动使 CI 失败的门禁。目前不能把“可以被 CI 调用”说成“已经实现了质量回归门禁”。

## 6. 本地优先接入方式与版本陷阱

### 已验证：同步本地执行

用当前安装的 langsmith 0.14.17，构造两个本地 Example、无外部模型的 target 和确定性 evaluator：

- evaluate(..., max_concurrency=2, num_repetitions=2, upload_results=False)。
- 显式本地 client：auto_batch_tracing=False，并提供 LangSmithInfo 避免能力探测请求。
- socket.connect 被替换为一旦调用就报错的拦截器。
- 得到 4 条结果，4 条都有正确 feedback，socket 调用 **0 次**。

这证明“继续本地运行”和“使用官方评测执行器”可以兼容；不需要为了调用开源评估器就把生产数据送到平台。

### 异步路径不能照参数名假定禁上传

同版本 aevaluate 的本地探针出现 trace POST/PATCH 尝试，即使传 upload_results=False 且环境追踪关闭。所有 socket 尝试被阻断；没有实际把样本发送出去。该路径未通过本次本地禁联网验证。

本地源码 _arunner.py:1302 的 _aforward 使用 tracing_context(enabled=True)，没有像同步 _runner.py:1945 那样根据 upload_results 选择 local。该参数同时会提示 beta。

因此建议以已验证的同步本地接口或直接本地评估器起步；需要异步吞吐时先验证并修复/选择合适的 SDK 版本，不在业务代码里仓促复制或 monkeypatch 上游私有实现。该发现限于本次安装版本和调用路径，不声称所有 LangSmith 版本都有相同问题。

### 当前追踪策略不等于可用的内容评测数据

logger.py:557 起把 trace payload 变成结构形状；728 行还使用 TracePolicy + omit_payload。结构、时序的保留有观测价值，但 judge 不能从字符串长度或字典形状判断回答是否忠于证据。

若未来引入线上内容评测，需要单独设计允许评测的数据：例如本地评分后只上传指标，或使用经过允许的合成/脱敏评测材料。S12 的常规 thread 多轮评测还要求根 trace 的输入/输出具备可用 messages 结构；仅有 thread_id 不够。不能只开启 LANGSMITH_TRACING 就宣称完成在线评测接入。

## 7. 建议实施顺序

1. **先修评测可信度。** 零分统计、评分状态、严格 schema、安全硬闸不被覆盖；明确行为 PASS 和质量合格的区别。
2. **补统一证据与运行记录。** 保存问题、回答、路由/子任务、模型消息、工具参数/结果/错误、检索/记忆证据、usage、时序和版本；按请求隔离，避免全局 recorder。
3. **小范围接入官方开源评估器。** 确定性工具参数/轨迹用 AgentEvals；质量 judge 用 OpenEvals 或保留经过校准的业务 evaluator。先选代表题，保留现有规则并行对照，核查不一致。
4. **统一实验执行。** 基于已验证的本地路径支持并发、主数据集重复运行、统一元数据、基线对比、只重评历史结果与 CI 阈值。记忆专项资源隔离完成前不共享并发执行。
5. **再评估平台闭环。** 有需求时接入版本化数据集、实验界面、标注队列、抽样在线/多轮评分与失败样本回流；不把上云当成前四步的前提。

建议的长期形态：**StarForge 定义题目、业务约束和证据；官方评估器处理通用匹配与 judge 接口；实验执行器处理运行与结果组织；平台按需承担协作和线上闭环。**

## 8. 本次验证范围

- 执行 `.venv\Scripts\python.exe -m pytest tests/eval -q -p no:cacheprovider`：**81 passed**，7.02 秒，另有 skyfield-data 星历文件过期警告。没有重跑真实天文计算质量基线。
- 额外执行了工具参数/重复调用漏判、真实零分均值、零质量仍 PASS、安全兜底覆盖、评分范围、同步 SDK 本地执行、异步 SDK 网络隔离探针。
- 没有进行真实模型质量重测、并发负载测试或线上 LangSmith workspace 检查。因此结论针对接线、判据与可复现的逻辑行为，不据此声称当前线上质量/延迟数值。
- 现有单测通过与探针发现缺口并不冲突：单测保障已经定义的断言，未定义的评分语义和边界不会自动得到保障。

## 9. 官方在线资料

以下均在 2026-11-10 实际联网读取。文中归纳与建议为审计分析，不将文档示例当成本项目实测性能。

- S1：[LangSmith Evaluation concepts](https://docs.langchain.com/langsmith/evaluation-concepts)：离线/在线、数据集/实验、代码/模型/人工评分、反馈回流与数据集版本。
- S2：[LangChain Agent Evals](https://docs.langchain.com/oss/python/langchain/test/evals)：轨迹匹配模式、参数比较与异步评估器。
- S3：[OpenEvals 官方 README](https://raw.githubusercontent.com/langchain-ai/openevals/main/README.md)：本地 evaluator、judge 模型、额外上下文变量、评分和结构化 schema。
- S4：[AgentEvals 官方 README](https://raw.githubusercontent.com/langchain-ai/agentevals/main/README.md)：轨迹与参数匹配、自定义比较器、轨迹 LLM judge。
- S5：[Evaluate a complex agent](https://docs.langchain.com/langsmith/evaluate-complex-agent)：最终回答、轨迹和单步三种评测层次。
- S6：[How to evaluate agents](https://docs.langchain.com/langsmith/evaluate-llm-application)：实验执行、并发、评估器与元数据。
- S7：[Run an evaluation asynchronously](https://docs.langchain.com/langsmith/evaluation-async)：aevaluate 的异步目标和并发用法。
- S8：[Run evaluations with pytest](https://docs.langchain.com/langsmith/pytest)：pytest 接线、反馈、HTTP 缓存、禁上传模式和断言。
- S9：[Add evaluators to an existing experiment](https://docs.langchain.com/langsmith/evaluate-existing-experiment)：不重新执行应用而补加评分。
- S10：[Run a pairwise evaluation](https://docs.langchain.com/langsmith/evaluate-pairwise)：实验成对比较、候选顺序随机化与中间 run 数据。
- S11：[Set up online evaluators](https://docs.langchain.com/langsmith/online-evaluations-llm-as-judge)：过滤、抽样及线上评测配置。
- S12：[Set up multi-turn online evaluators](https://docs.langchain.com/langsmith/online-evaluations-multi-turn)：thread 生命周期与 messages 前提。
- S13：[LangGraph Test](https://docs.langchain.com/oss/python/langgraph/test)：独立 checkpointer、节点与局部路径测试。
- S14：[LangChain Unit testing](https://docs.langchain.com/oss/python/langchain/test/unit-testing)：官方 fake model 与 InMemorySaver 测试方式。
- S15：[LangSmith SDK 官方异步执行器源码](https://raw.githubusercontent.com/langchain-ai/langsmith-sdk/main/python/langsmith/evaluation/_arunner.py)：交叉核对 API 形态；本报告的版本陷阱结论以本地 0.14.17 源码与探针为准，不把 main 分支视为固定发布版本。
