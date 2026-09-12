# 修复：研究员节点把整个系统提示词拼没了（运算符优先级）

> 用户报的现象：看完一屏天文图后追问"补充一下"，回答是
> 「抱歉，我这边没有看到你想补充的上文内容——目前只收到"补充一下"这四个字」。
> 根因是 `researcher_node` 里一个**运算符优先级**问题，一行之内静默丢掉了
> 对话历史、长期记忆、"必须联网"的指令与重规划说明。

## 一、怎么定位的（过程比结论有用）

按"先看事实、再谈推测"的顺序走了四步，前三步都在**排除**：

1. **前端发了什么** —— `web/src/api.ts` 只发 `{request, thread_id}`，没有本地历史。
   排除。
2. **历史从哪来** —— `stream_answer` 用 `graph.astream({"request", "user_id"}, config={thread_id})`，
   跨轮历史全靠 checkpointer。于是检查 checkpointer：
   `AsyncRedisSaver`，Redis `PING -> True`，**6756 个 checkpoint 键在写**。排除"没持久化"。
3. **状态里到底有没有历史** —— 直接读那个 thread 的 checkpoint：

   ```
   route (next) = 'research'
   request      = '补充一下'
   conversation = ['用户：我想看今日的天文图',
                   '助手：# 今日天文图（NASA APOD）…M83…',
                   '用户：补充一下',
                   '助手：抱歉，我这边没有看到你想补充的上文内容…']
   ```

   **历史齐全，路由是 research。** 那问题只可能是"历史没被喂进提示词"。
4. **看提示词怎么拼的** —— 一眼看到问题。

前两步是排除法：如果停在"Redis 是不是挂了"或者"前端是不是没传历史"，
会往完全错误的方向修。**第 3 步是关键** —— 直接读持久化状态，把"状态对不对"
和"喂没喂给模型"这两件事分开。

## 二、根因

```python
{"role": "system", "content": (
    ("以下是与用户相关的画像（L3），回答时结合：\n" + profile_text + "\n")
    if profile_text else ""
    "以下是长期记忆中的研究结论（历史背景）：\n"
    f"{memory_text}\n"
    "注意：如果用户问的是最新动态…必须用搜索工具获取最新信息…\n"
    "另外参考之前的研究对话：\n" + history + _replan_note(state)
)},
```

Python 把 `A if 条件 else B` 里的 `B` 解析成**后面整串相邻的字符串字面量**。
实测：

| `profile_text` | 实际拼出来的内容 |
|---|---|
| 空 | 记忆 + 联网指令 + 对话历史 + 重规划说明（**正确**） |
| 非空 | **只有第一行画像**（其余全部丢失） |

而 `profile_text` 非空是**常态** —— 只要有画像就有值，也就是绝大多数真实用户。
所以这条路径对多数人一直是坏的：研究员拿不到历史、拿不到记忆、
也拿不到"必须联网"那条指令（后果是它可能一次都不搜，而研究类回答没有来源正是
证据门控存在的理由）。

调试时没发现，是因为它**什么都不报错**：提示词少几段，模型只是表现得"笨一点"。

## 三、修法

改成**显式拼列表**，条件分支在结构上不可能再影响别的内容：

```python
sys_parts = []
if profile_text:
    sys_parts.append(f"以下是与用户相关的画像（L3），回答时结合：\n{profile_text}\n")
sys_parts.append("以下是长期记忆中的研究结论（历史背景）：\n" f"{memory_text}\n" "注意：…")
sys_parts.append(_history_text(state))
sys_parts.append(_replan_note(state))
...
{"role": "system", "content": "".join(sys_parts)},
```

顺带把 `"\n".join(state.conversation)` 换成 `_history_text(state)`：
后者会带上 `state.summary`（对话被压缩后的摘要），而**另外四个专家节点都用的它**，
只有研究员这一处用了裸 conversation。今天因为摘要从不触发（未到 10 轮阈值）
所以看不出差别，但留着就是一颗定时炸弹。
（`_history_text` 自己的 `return A + B if parts else ""` 是**正确**的 ——
条件表达式在最外层，不是中间。）

## 四、验证

新增 `tests/test_expert_prompt_assembly.py`，7 条，用 monkeypatch 截获提示词原文断言
（不调模型、不触网）。断言的关键是**必须同时覆盖"有画像"和"没画像"两种情况** ——
只测没画像的那种，这个 bug 会安然无恙地躲过去。

**突变验证**（这一步不能省）：把 `"".join(sys_parts)` 换成
`sys_parts[0] if profile_text else "".join(sys_parts)`（等价于原 bug 的实际效果），
4 条精准变红：

```
FAILED test_history_survives_a_non_empty_profile
FAILED test_memory_and_search_instruction_survive_a_non_empty_profile
FAILED test_summary_is_included
FAILED test_replan_note_is_included
4 failed, 3 passed
```

另 3 条仍绿 —— 它们测的是别的性质（画像该带、无画像不留空表头、问句走 user 消息），
不受这个 bug 影响，符合预期。还原修复后 7/7。

再用**用户那条真实的 checkpoint 状态**跑一遍节点（不调模型），确认提示词里
现在有完整历史：

```
含「对话历史」表头 : True
含角色标记 用户：  : True
含助手标记 助手：  : True
含联网指令        : True

--- 从「用户：」开始的原文 ---
用户：我想看今日的天文图
助手：# 今日天文图（NASA APOD）
**标题：** M83: The Southern Pinwheel（南风车星系）
```

## 五、排查过程中我说错的两句话（留档）

1. 我一度断言 `summarize_node` 的 `turns` **恒为 0**、摘要永远不触发 ——
   **错了**。我只看了 `_expert_result` 和 `chatbot_node`，没注意
   `supervisor_node` 会追加 `f"用户：{state.request}"`。Redis 里的 checkpoint
   确实有 `用户：` 条目，计数是正确的。
2. 第一次验证时我报"含对话历史: False" —— 那是我检测用的字符串打错了
   （真实问句是"我想看**今日**的天文图"，我写成了"今天"）。
   换用角色标记 `用户：` 复核才得到正确结论。

两条都说明同一件事：**结论要么来自读到的数据，要么别写。**

## 六、影响面

这个 bug 影响的不只是"追问丢失上下文"。研究员拿不到"必须用搜索工具获取最新信息"
那条指令时，它可能一次都不搜 —— 而 research 路由的回答没有外部来源正是
`evidence_gate_node` 存在的原因。所以它也是"研究类回答为什么有时没有来源"
的一个候选解释。**修复后需要重跑一次 40 题测评**才能确认这部分影响（见下）。

## 七、验证

| 层 | 结果 |
|---|---|
| 新增回归测试 | 7/7，且突变验证确认能抓到该 bug |
| `python -m pytest -q` | **292 passed**（285 + 7） |
| 真实存档状态复现 | 提示词已含完整对话历史与联网指令 |

**未做**：40 题端到端测评（约 1 小时、真实烧额度）。修复本身有单测与真实状态双重
证据，但"研究类回答的来源覆盖率是否因此提升"需要重跑测评才能回答 —— 那是一次
独立的验证动作，没有和这次修复捆在一起做。
