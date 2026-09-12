# 阶段 11：工作记忆改回**每轮注入**（照 giftia）

> 用户指令：「https://github.com/wenbo-zhang1/giftia 这是项目地址，去看，照他的改」
> 本阶段只做了一件事：**撤回阶段 10**。

## 一、先说怎么拿到源码的

GitHub 在这台机器上**不通**：`git clone` 报 `expected flush after ref listing`，
`github.com:443` 直连超时，七个代理镜像全挂。但两条路是通的：

| 通 | 不通 |
|---|---|
| `api.github.com`（200） | `github.com` |
| `codeload.github.com`（301→200） | `raw.githubusercontent.com`（000） |
| `cdn.jsdelivr.net` / `testingcf.jsdelivr.net` | `fastly.jsdelivr.net`（301 后断） |

所以直接下 tarball：`curl -sL codeload.github.com/wenbo-zhang1/giftia/tar.gz/refs/heads/main`。
**下次要读别的 GitHub 项目，走这条路，别再试 git clone。**

## 二、giftia 的工作记忆：每轮都注入

`backend/working_memory.py:1-9` 的模块 docstring 自己写着：

```
工作记忆 vs 长期记忆：
- 工作记忆：当前状态摘要，**始终注入 system prompt**，跨对话持久
- 长期记忆：具体事实/事件，按相关性检索，按遗忘曲线衰减
```

调用点（两处，非流式 + 流式各一）：

- `backend/emotion_graph.py:446-448` —— `memory_retrieval` 节点每轮 `format_for_prompt(user_id)`
- `backend/emotion_graph.py:824-826` —— `_run_memory_retrieval` 同样每轮调

注入位置也值得注意（`emotion_graph.py:372-390`）：它把工作记忆、档案卡、
会话摘要、情感状态、检索到的记忆**五样并排**塞进同一条 system message：

```
你对用户的整体了解（跨对话持久）：{working_memory_text}
{profile_context}
之前聊了什么：{conv_summary}
用户现在的心情：{emotion_summary}
你记得关于用户的事：{memory_context}
```

`working memory`（按用户）与 `conv_summary`（按会话）**同时在场**，
giftia 不认为这是重复。

## 三、撤回阶段 10

阶段 10 把判据改成了 `not state.conversation`（只首轮注入），理由是
"从第二轮起 `_history_text` 注入的按会话 `summary + conversation` 已覆盖同一批内容"。

**这个理由是错的。** `_history_text` 的 summary 活在 thread checkpoint 里、按会话存；
工作记忆在 SQLite 里、按用户存。会话一换，checkpoint 为空而工作记忆有内容 ——
那正是它存在的场景。两者不是同一份数据的两个副本，是**两个作用域**。

改动（`src/starforge/multiagent.py:743-757`）：

```python
if _WORKING_MEMORY:          # 去掉 and not state.conversation
```

并在注释里写明**别再以"重复"为由收紧它**，附 giftia 的行号出处。

## 四、验证

- `tests/test_working_memory.py`：`test_working_memory_not_injected_after_first_turn`
  改成 `test_working_memory_injected_every_turn`，断言第二轮**仍然注入** ——
  这条测试的作用从此反过来了：锁住"每轮都注"，防止将来又被砍掉
- 既有两条（`test_load_memory_node_injects_working_memory` 传空 conversation、
  `test_working_memory_can_be_disabled`）语义未变，仍通过
- 235 → 236 → **236 passed**

## 五、文件

| 文件 | 改动 |
|---|---|
| `src/starforge/multiagent.py` | `load_memory_node` ⑤ 段去掉 `not state.conversation`，重写注释 |
| `tests/test_working_memory.py` | 1 条测试反向改写 |
| `README.md` / `docs/memory-system.md` | 4 处"首轮注入"改回"每轮无条件注入" |
| `docs/2026-09-12-stage10-*.md` | 顶部加撤回横幅，注明哪几节已失效 |

## 六、没做的事

giftia 的记忆架构还有一处与我们**结构不同**，本阶段按用户选择未动：

**giftia 没有"整段回答值不值得存"的门控。** 它的图是四节点线性
（`emotion_graph.py:589-593`），`memory_storage` 无条件调
`extract_and_store_facts`（`memory_manager.py:1014-1058`）；"不存"的逻辑全在提炼器里
（`_filter_low_quality_facts:1101` 只丢长度<5/残句/重复前缀），且提炼为空时
**兜底存 `[对话摘要]`**——默认偏向是"存"。

我们的 `memory_postprocess_node`（`multiagent.py:431-488`）是反过来的一次 LLM 判断：
对整段回答下 yes/no，判据是"短时效信息不存"，而它看到的是**问题 + 回答** ——
所以问题里出现"最新进展"这类词，整段带完整来源的回答会被判 skip。
另有三条静默丢记忆的路径（`:437` memory_high 直接 skip、`:470` 解析失败默认 skip、
`:479` 缺字段默认 skip）。

用户报的就是这个 bug，**目前仍未修**。
