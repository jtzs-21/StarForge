# 语义缓存的 embedding 改用 `init_embeddings`

> **一句话**：`core/cache.py` 里手搓的 `OpenAI(...).embeddings.create(...)` 换成
> `langchain.embeddings.init_embeddings(..., provider="openai", check_embedding_ctx_length=False)`，
> 向量按位相同（cosine = 1.0），调用方 `_embed()` 的签名与 lru_cache 全部不变。

---

## 一、为什么能换

DashScope 跑的是 OpenAI 兼容口，`init_embeddings("xxx-embedding-v3", provider="openai",
base_url=..., api_key=...)` 直接能接。**但必须显式关掉 `check_embedding_ctx_length`**：
LangChain 的 OpenAIEmbeddings 默认在本地用 tiktoken 把文本切成 token 数组再发，
DashScope 只吃原始字符串，不关这个开关请求会被拒 —— 这是换到官方封装时唯一的坑。

对比实测（同一句话）：

```
现有路径        dim=1024  head=[0.0126, 0.0176, -0.0228]
init_embeddings dim=1024  head=[0.0126, 0.0176, -0.0228]
cosine = 1.0
```

换句话说：换成官方封装后，L3 语义缓存里已有条目的向量与新查询仍然可比，**不需要重建缓存**。

## 二、换完之后的样子

`_get_embed_client()`（返回 OpenAI 客户端）→ `_get_embed_model()`（返回 `Embeddings` 实例），
双检锁的位置和理由都不变；`_embed_cached` 从 `client.embeddings.create(...).data[0].embedding`
变成 `model.embed_query(text)`，lru_cache 的 512 条进程内缓存原样保留。

顺手把 `from openai import OpenAI` 从 `cache.py` 去掉了（现在只有评测脚本还直接用它连判分模型）。

## 三、验证

- 全量 `pytest tests`：651 passed / 1 failed（仍是本机没 Redis 的那条墙钟并发用例）。
- 三处测试桩跟着改：`test_lazy_init_race`（并发只建一个模型）、`test_embed_cache`（同文本命中缓存）、
  `test_mem0_compat`（mem0 的 embedding 必须走同一份 lru_cache）—— 断言一条没松，只换了假对象的形状。
- 真实端点：`_embed("木星大红斑有多大")` → 1024 维，模型类型 `OpenAIEmbeddings`。
