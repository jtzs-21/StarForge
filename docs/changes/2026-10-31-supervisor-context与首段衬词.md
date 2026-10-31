# 总指挥的 context + 「开始写了却没字」的那几秒

> **一句话**：专家拿不到 `context` 是两条路分别缺的（JEV 快路径压根不填、
> 兜底又只在记忆命中时才生效）；而"说完 write it 之后干等"不是流式坏了 ——
> 是模型在工具循环里先吐了两三个字的衬词，前端收到就切到"正文模式"关掉了思考气泡，
> 之后它又想了 4.7 秒，屏幕上什么都没变。

---

## 一、总指挥为什么不给专家 `context`

`transfer_to_<专家>(task, context)` 的 `context` 是"由总指挥决定给多少背景"。
线上日志里它是空的，原因有三层，**每层都能单独让 context 变成空**：

1. **JEV 快路径**（`conf ≥ 0.85 且 compound_p ≤ 0.2`，单部分请求基本都走这条）
   由 `JevFastPath._synthesize` 直接造一条 `AIMessage` 顶替总指挥的首调 ——
   不经过 LLM，**没有人会去填 `context`**。提示词里"单部分也要填 context"对它
   完全无效，因为那次调用根本没发生。
2. **兜底被绑在错误的开关上**。`_run_expert` 里补记忆切片的条件是
   `not context and _MEMORY_MODE.get()`。`_MEMORY_MODE` 的语义是"这一轮用不用
   记忆回答版**提示词**"，与"能不能带背景"是两件事。于是记忆没命中、或者
   复合题（`_use_memory_agent` 为假）时——总指挥一留空，专家就彻底没有背景。
3. 即便走 LLM 路由，模型也常常省略这个可选参数。

实测（2026-10-28 14:58 那轮真实请求）：

```
14:58:03 [model] supervisor 调用模型，当前 1 条消息
14:58:03 jev_fastpath 0.00s（顶替首调 → transfer_to_researcher）
14:58:03 [team] 总指挥没给 context，按记忆切片兜底 3 条
```

`jev_fastpath` 与"没给 context"是同一毫秒 —— 就是第 1 条。

**改法（三处，都是确定性的，不靠提示词祈祷）**：

- `JevFastPath._synthesize`：造 tool_call 时把记忆切片一起塞进 `args["context"]`；
  切片为空就不加这个键（别塞空串占 token）。
- `_run_expert`：兜底**不再看 `_MEMORY_MODE`**。`memory_high` 只管用哪套提示词
  （False = 必须先联网查证），背景该给还是给。
- 加一行 `[team] 交给 X：task N 字 / context M 字`，以后这个问题在日志里
  一眼就能判，不用再猜。

## 二、`write it` 之后那几秒是哪来的

### 2.1 先排掉"模型自己不出字"

直接对 `ChatDeepSeek` 打一次带思考的流式（提示词里塞 8 段假检索结果）：

```
reasoning 分片 413 个，content 分片 816 个（1447 字），总 8.34s
首个 reasoning 0.73s / 末个 reasoning 3.81s / 首个 content 3.81s
reasoning→content 间隙 0.00s
```

模型侧**没有空档**：思考一结束，正文紧接着就来。

### 2.2 再看真实 agent 图（假 search，其余全是线上那套）

逐块打点，一次典型运行的时间线：

```
 1.72s →  3.07s  think    203 块      ← 第一轮：想完调工具
 3.11s →  3.44s  model     41 块      ← 工具调用分片
 3.44s →  3.44s  text       2 块      ← ⚠️ "好的"这一类衬词
 3.71s →  3.71s  model      1 块
 3.91s →  8.11s  think    522 块      ← 又想了 4.2 秒（屏幕上什么都没变）
 8.13s → 12.65s  text     579 块      ← 真正的报告
```

**没有一处的相邻间隔超过 0.8 秒**——流式链路是通的。问题在于那 2 个 text 块：
前端 `store.ts` 一收到 `delta` 就 `hasContent = true`，而思考气泡的 `v-if` 是
`streaming && !hasContent`。于是衬词一到，思考气泡整个消失，正文区只有两三个字，
模型却还在想（3.91→8.11s）。用户看到的就是"它说 write it 了，然后卡住了"。

### 2.3 改法：首段先攥一下，认出是衬词就扔

`stream_answer` 加了个**按路径**的首段暂存区 `_lead_buf`：

- 正文第一段不足 20 字、且不像正文开头（没换行、不以 `# > - * | ** 【 「 1.` 起头）
  → 先攥着，不发 delta。
- 攥着的时候出现**思考块**或**空块（工具调用分片、纯用量块）** → 那是"我还没写完，
  先想想/先查查"的信号，直接把这段扔掉，`_lead_buf` 清空，思考气泡不被关掉。
- 长到 20 字 / 出现换行 / 一眼是 Markdown 结构 → 立刻放行（`_flush_leads`）。
  报告和传记都是 `# 标题` 开头，所以真实首字**没有延迟**。
- 收尾前必须 `_flush_leads()` 一次，且必须在合成答案、收尾补发**之前** ——
  否则那几个字会排到答案后面，变成"读完了又来一句"。

`_is_process_text` 那道旧判断保留（它只管每条路径的第一个块），两者叠加：
识别得准（等下一个信号再判），又不牺牲首字。

## 三、SSE 的"两个局限"对我们不成立

- **只支持 GET** 是浏览器 `EventSource` 的限制，不是 SSE 协议的限制。我们的
  `web/src/api.ts` 用的就是 `fetch('/api/ask/stream', {method: 'POST'})` +
  `body.getReader()` + `TextDecoder` 自己拆帧，Authorization 走的请求头。
  换 `EventSource` 才会退回 GET + query 传 token。
- **只支持纯文本** 是真的（`data:` 之后是 UTF-8 文本，二进制要 base64），但我们的
  负载本来就是 JSON 文本，这条不构成限制。

也就是说我们现在这条链路**已经是 "Streamable HTTP" 的形状**了：单端点、POST、
响应体是 `text/event-stream` 的分块流。MCP 2025-03-26 定义的那套里，我们**只差
可恢复性**（`id:` + `Last-Event-ID` 重放）——真要补，得有"按 request_id 存已发事件"
的缓冲，代价是每轮要留几十 KB 到 Redis。当前用 `done.answer` + 前端打字机收尾
兜住了"流断了也要拿到完整答案"，所以没做。

可选的小改动：把 media type 换成 `application/x-ndjson`（一行一个 JSON），
前端解析从"空行分帧 + data: 前缀"变成"按行切"，少一层解析；代价是丢掉
`EventSource` 兼容（我们本来就不用）。收益很小，没改。

## 四、改了哪些文件

- `src/starforge/orchestration/multiagent.py`
  - `_run_expert`：context 兜底与 `_MEMORY_MODE` 解绑 + 交接日志
  - `JevFastPath._synthesize`：快路径带上记忆切片
  - `_LEAD_HOLD_CHARS` / `_looks_like_body` / `_lead_buf` / `_flush_leads` / `_drop_lead`
- `tests/agent/test_stream_answer.py`：4 条新用例（衬词、铺垫、真开头、顺序）
- `tests/agent/test_jev_fastpath.py`：2 条（快路径带 context / 无记忆时不加空键）
- `tests/agent/test_compound_memory.py`：原用例锁的是旧契约（弱命中也别给背景），
  改成新契约（背景照给，`memory_high` 仍为 False 以保住联网）

## 五、验证

`tests/agent` 196 passed / 1 skipped，其中 `test_stream_answer.py` 63 条、
`test_jev_fastpath.py` 26 条全绿。

唯一红的是 `test_two_handoffs_in_one_turn_also_run_in_parallel`（5.2s vs 0.75s）——
**改动前的基线同样红**，与本轮无关（环境里 JEV 探测走了真网络）。
