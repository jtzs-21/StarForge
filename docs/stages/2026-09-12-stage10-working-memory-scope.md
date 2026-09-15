# 阶段 10：工作记忆改成**只在会话首轮注入**

> ## ⚠️ 本阶段已于当天被撤回 —— 见 [阶段 11](2026-09-12-stage11-working-memory-every-turn.md)
>
> 撤回理由：用户拿到 giftia 源码后确认，giftia 的 `working_memory.py:7` 写明
> **"始终注入 system prompt"**，`emotion_graph.py:446` 每轮调 `format_for_prompt`。
> 本阶段判断的"重复"是误判 —— `_history_text` 按会话、工作记忆按用户，作用域不同。
> 下面的分析中，第一、二节（Redis 给不了跨会话）仍然成立，第三、四节已被推翻。

> 用户问：「你之前是不是参考了 giftia 的工作记忆吗？我们不是用 redis 做了持久化存储吗，
> 那不是就可以跨会话了？工作记忆这部分是不是也多余了？」
> 前半个前提是错的，后半个指向了一处真重复。

## 一、先纠正：工作记忆不是从 giftia 来的

全仓搜过，giftia 只出现在两处 —— `extraction.py` 的 `_extract_facts` 三层结构
（`docs/2026-09-11-changes.md:65`）与前端的组件化/设计系统（`:159-160`）。
工作记忆没有 giftia 出处。

## 二、Redis 给不了跨会话（键不一样）

`AsyncRedisSaver` 按 **`thread_id`** 存，而前端**每个会话换一个 thread_id**：

- `web/src/store.ts:32-33`：`curId` 取不到就 `mkId()` 新建
- `web/src/store.ts:121`：`newSession()` 再生成一个新 id
- `schemas/ask.py:6` 的注释自己写着：*"同 id 挂接历史上下文，**换 id 开新会话**"*

点"新会话"之后那个 thread 的 checkpoint **是空的**。Redis 提供的是**会话内**连续，
不是跨会话。所以"换会话就断片"这个洞是真的。

## 三、但确实有一处真重复

| 来源 | 内容 | 作用域 |
|---|---|---|
| `_history_text` 注入的 `summary + conversation` | 摘要 + 最近对话 | **按会话**（thread checkpoint） |
| 工作记忆注入的 `summary + open_topics` | "最近聊了什么 + 待跟进" | **按用户**（SQLite） |

单会话里模型两样都收到 —— `summarize_node` 维护的按会话摘要与工作记忆的摘要
说的是同一批内容。工作记忆**唯一不可替代的时刻是会话第一轮**（checkpoint 为空）。

## 四、改动

`load_memory_node` 的注入条件加一个判断：

```python
if _WORKING_MEMORY and not state.conversation:
```

判据是 `not state.conversation`：conversation 跨轮累积、**不在 `begin_turn` 里清**
（那个函数的注释专门写明"不能在这里清"），所以"空"就等价于"本会话第一次跑"。

**写入侧不变**，仍每轮在后台更新 —— 否则切会话时它记着的还是更早那一轮。

收益：单会话内不再重复注入；每轮少一个污染面（原先无条件注入，见
`docs/2026-09-12-changes.md:40` 那次误归因：`v2-teach-01` 先被怀疑是工作记忆污染，
真凶是 L3 语义缓存）。

## 五、验证

- `236 passed`（新增 1 条：首轮注入、第二轮不注入）
- 既有的两条测试传的是空 `conversation`（即首轮），改动后语义不变，仍通过

## 六、文件

| 文件 | 改动 |
|---|---|
| `src/starforge/multiagent.py` | `load_memory_node` ⑤ 段加首轮判据 + 重写那段说明 |
| `tests/test_working_memory.py` | 新增 `test_working_memory_not_injected_after_first_turn` |
| `README.md` / `docs/memory-system.md` | 三处"每轮无条件注入"改为"只在新会话首轮注入" |
