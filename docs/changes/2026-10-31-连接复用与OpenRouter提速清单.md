# 按 OpenRouter 那份提速清单过了一遍：只有一条对我们成立，已经补上

> **一句话**：`:nitro` / `preferred_max_latency` / `sort` 是 OpenRouter 的**多供应商
> 路由**参数，我们是直连 DeepSeek 单供应商，没有可路由的对象；响应缓存我们**已有**
> （在检索层）；真正该抄的是最后那条"保持 HTTP 长连接"—— 而且我们不只是没做，
> 还顺手踩了个坑：异步路径压根没拿到我们创建的 client。

---

## 一、逐条对照

| 清单上的做法 | 对我们 | 说明 |
|---|---|---|
| 模型后加 `:nitro` 强制走最快供应商 | ❌ | 我们 `deepseek_base_url` 直连官方，只有一家，无从挑选。跨到 OpenRouter 才会出现"官方 vs 第三方托管 DeepSeek"的延迟差，但代价是 `reasoning_content`（思考模式）支持因供应商而异 —— 我们的提示词和思考流全压在这上面 |
| `preferred_max_latency: {p90: 2.5}` | ❌ | 同上，是"在多个供应商里按 p90 挑"的参数 |
| `sort: {by: price}` + `preferred_min_throughput` | ❌ | 成本/吞吐的权衡，同样依赖多供应商 |
| 响应缓存 `X-OpenRouter-Cache: true` | 🟡 已有等价物 | 我们的 `core/cache.py::qa_get` 是**检索层**语义缓存（同一问题命中缓存就不再打 Milvus + 重排 + 联网），命中直接复用 `memory_text`/`old_memory`。它不缓存最终答案，因为答案跟对话历史、记忆版本强相关，跨轮复用会答错 |
| 保持 HTTP 长连接（连接池） | ✅ **踩了坑** | 见下 |

## 二、连接池：不只是没复用，异步栈还整个漏了

原来 `_build_llm()` 每次调用都 `httpx.Client(trust_env=False)` 新建一个 ——
而它在**每次请求**的好几个节点上都会被调一遍：安全门（首字前）、评审、记忆决策、
收尾、标题流。也就是说一次提问要新建 2~4 个客户端、2~4 次 TCP 建连 + TLS 握手。

更隐蔽的一处：`langchain_openai` 只把 `http_client` 交给**同步**栈；异步栈用的是
`http_async_client`，没给就 `openai.AsyncOpenAI()` 自己新建一个（默认
`trust_env=True`）。所以：

- 异步路径一次都没复用（每次模型实例一个新连接池）；
- 而且它**没吃到** `trust_env=False` —— 同步/异步两套栈对代理环境变量的态度不一致。

**改法**（`agents.py`）：

- `_build_llm()` **按事件循环缓存**：同一循环内返回同一个实例，连接池自然复用。
  按循环分桶是因为 `httpx.AsyncClient` 绑循环，跨循环用会炸（测试里每条
  `asyncio.run` 就是一个新循环）；每个 `thinking` 只留最近一份，不会随用例增长。
- 同步/异步两个 client 都**进程级共用**，异步的显式给 `http_async_client`，
  两边都 `trust_env=False`（行为统一，代价是仍不支持环境变量代理，与原同步栈一致）。
- 连接池参数 `max_connections=64 / max_keepalive=16 / keepalive_expiry=60s`。
- `api.py` 关停时 `aclose_llm_clients()`，别让 socket 被硬掐。

## 三、实测（本机，同一个最小请求连打 4 次，取第 2~4 次均值）

```
A 每次新建 ChatDeepSeek : 0.92s / 0.92s   （两轮）
B 复用缓存实例          : 0.74s / 0.69s
```

**每次模型调用省 0.18~0.23s**，与社区给的 100~200ms 量级一致。一次提问里
安全门/评审/记忆决策加起来通常是 3 次调用 → 每轮省 0.5~0.7s；安全门那次
还直接压在**首字之前**。

注：这是单次最小请求的纯网络开销；真实提问的模型时间是秒级，所以这 0.2s 属于
"白扔掉的开销"，不是主要瓶颈 —— 主要瓶颈仍是模型思考时长（见
`2026-10-31-supervisor-context与首段衬词.md` 里的实测）。

## 四、改了哪些文件

- `src/starforge/orchestration/agents.py`
  - `_HTTP_LIMITS` / `_llm_timeout()` / `_running_loop()`
  - `_shared_sync_http()` / `_shared_async_http()` / `aclose_llm_clients()`
  - `_build_llm()`：改为按循环缓存 + 双栈共用 client
- `src/starforge/api.py`：lifespan 收尾关掉 LLM 连接池
- 全量测试：`616 passed, 8 skipped`，唯一红的是
  `test_two_handoffs_in_one_turn_also_run_in_parallel`（改动前基线同样红，
  环境里 JEV 探测走真网络）

## 五、还没做、但清单里值得考虑的

**答案级缓存**只对"重试/评测套件反复跑同一题"有价值。做成
`开关键 + 只对无记忆命中、时效词为假的单部分请求生效`，命中就直接把上次的
`answer` 按 delta 打完。风险是与对话历史耦合，必须先想清楚"同一个 thread 里
追问"这类情形，否则会把上一轮的结论当成这一轮的答案。
