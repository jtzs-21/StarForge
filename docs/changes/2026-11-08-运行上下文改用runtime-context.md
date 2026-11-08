# 每轮的身份从 contextvars 换成 `runtime.context`

> **一句话**：`_MEMORY_MODE` / `_MEMORY_SLICE` / `_USED_TOOLS` 三个 contextvar 删掉，
> 换成 `TeamContext` 数据类 + `create_agent(context_schema=...)` + `ainvoke(..., context=ctx)`，
> 工具里用注入的 `ToolRuntime` 读、中间件里用 `request.runtime.context` 读。

---

## 一、原来为什么是 contextvar

专家是按名字在 import 期构建的**单例**（`_TEAM_WORKERS`），"这一轮要不要用记忆版"、
"这一轮的记忆切片是什么"却是**每轮**才知道的。绑不进闭包，于是只能塞进模块级
contextvars，由 `team_node` 每轮 set、跑完 reset。

这条路的代价写在那段注释里："绑不进闭包 —— 只能由 team_node 放进上下文"。
真正的问题是它是**进程级可变状态**：忘了 reset、跨线程、后台任务里丢上下文，
都会变成"上一轮的记忆串到这一轮"。三个变量 + 三个 token + 三段 finally 就是为它付出的形状。

## 二、现在怎么传

`langgraph` 本来就有一个给单次运行注入依赖的东西：`context=`。图编译时声明
`context_schema=TeamContext`，调用时 `ainvoke(input, config, context=ctx)`，
之后**工具里**从注入参数 `runtime: ToolRuntime[TeamContext]` 读，**中间件里**从
`request.runtime.context` 读。它是随这次运行走的，天然按调用隔离，不需要 set/reset。

接线只动了团队图那一层：

- `_build_team_graph` 加 `context_schema=TeamContext`；
- `team_node` 建 `TeamContext(memory_mode=_use_memory_agent(state), memory_slice=...)` 并传进去；
- 交接工具 `transfer_to_*` 收 `runtime`，把同一份 ctx 交给 `_run_expert`；
- 跑完从 `ctx.used_tools` 读"专家到底联没联网"（沉淀判据）。

专家 agent 本身**没有**加 `context_schema`：它们要的 `memory_high` 一直是从 state 传进去的
（`_memory_variant` 读 state），跟这条路无关。少一层声明，少一处会漂的契约。

## 三、验证

新增 `test_the_handoff_tool_reads_the_run_context`：不走 `_run_expert`，而是**真的让总指挥
吐一个 `transfer_to_researcher` 调用**，跑真正的团队图，断言专家收到的 `memory_text`
是这一轮的记忆切片。这条用例就是"换掉 contextvars 之后上下文还过得去"的判据 ——
只测 `_run_expert` 是测不到工具那一段的。

其余受影响的用例是同名语义迁移（把 `_MEMORY_MODE.set(...)` 换成构造一个 `TeamContext` 传参），
断言的仍然是"总指挥留空时专家也能拿到记忆切片""弱命中不开记忆版"这两条产品规则。

真实端点跑了一轮流式（`stream_answer("木星大红斑有多大？")`）：正文 4509 字、`done` 帧正常、
工具状态与来源都在，墙钟 46.5s。

## 四、顺带记一条踩过的坑

想给嵌套的专家调用传 `config`（让它也逐 token 流出、按路径归属）—— **不要**。
实测把 `config` 传进 `agent.ainvoke` 后，流式消息的 `lc_agent_name` 会被**外层**覆盖，
`_owner_of` 于是把专家正文全判成总指挥的、整段丢掉，等于彻底没有流式。
现在的写法（不传 config，靠回调上下文继承）反而是对的：token 照样逐块到，归属也准。
