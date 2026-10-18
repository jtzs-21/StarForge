"""mem0 依赖面守卫（全部离线，不连 Milvus / 不调 LLM）。"""
import inspect
from types import SimpleNamespace

import mem0.memory.main as mem0_main
from mem0 import Memory

import starforge.sources.memory  # noqa: F401  —— 导入它才会打上下面那个补丁

# ── 补丁：中文不能被英文词形还原截断 ──────────────────────────────────────

def test_lemmatizer_patch_is_in_effect():
    """mem0 的 `lemmatize_for_bm25` 必须是恒等函数，否则中文会被截断。"""
    sample = "观测木星前需让眼睛适应黑暗约 20 分钟，要用也请用红光手电"
    assert mem0_main.lemmatize_for_bm25(sample) == sample, \
        "补丁失效了：mem0 改了导入方式？中文记忆会在界面上被截断且不报错"

def test_lemmatizer_patch_targets_the_right_module():
    """补丁必须打在 `mem0.memory.main` 上，**打 `mem0.utils.lemmatization` 没用**。"""
    assert "lemmatize_for_bm25" in vars(mem0_main), \
        "mem0.memory.main 里没有这个名字了 —— 它的导入方式变了，补丁需要重新对准"

# ── API 形状：参数名错了会被 kwargs 静默吞掉 ───────────────────────────────

def test_search_accepts_top_k_not_limit():
    """`search()` 的条数参数叫 `top_k`。"""
    params = inspect.signature(Memory.search).parameters
    assert "top_k" in params, f"search 的条数参数改名了: {list(params)}"
    assert "filters" in params, "search 的过滤参数改名了"
    assert "threshold" in params, "search 的阈值参数改名了"
    assert "explain" in params, "search 的 explain 没了 —— 取不到 semantic_score"

def test_search_threshold_accepts_zero():
    """我们传 `threshold=0.0`（让 mem0 别按它默认的 0.1 抢先过滤）。"""
    from mem0.memory.main import _validate_search_params
    _validate_search_params(threshold=0.0, top_k=5)   # 不抛就算过

def test_add_accepts_prompt_and_infer():
    """`add()` 必须收 `prompt=`（我们的中文/时效规则靠它传下去）与 `infer=`。"""
    params = inspect.signature(Memory.add).parameters
    assert "prompt" in params, "add 没有 prompt 参数了 —— 规则传不下去"
    assert "infer" in params, "add 没有 infer 参数了 —— 测评的 mock 分支没法存原文"
    assert "metadata" in params, "add 没有 metadata 参数了 —— topic 存不进去"

# ── 建表必须走在我们这边，且早于 mem0 ─────────────────────────────────────

def test_get_memory_ensures_collection_before_constructing(monkeypatch):
    """`_get_memory()` 必须**先建表**、再构造 mem0。"""
    import starforge.sources.memory as M

    class _FakeMemory:
        """够用的假 Memory：`_get_memory` 构造完会去覆盖 `embedding_model.embed`"""
        class _Emb:
            embed = None
            embed_batch = None
        embedding_model = _Emb()

    order: list[str] = []
    monkeypatch.setattr(M.store, "get_client", lambda: object())
    monkeypatch.setattr(M, "_ensure_collection",
                        lambda _client: order.append("ensure"))
    monkeypatch.setattr(M.Memory, "from_config",
                        staticmethod(lambda _cfg: (order.append("mem0"), _FakeMemory())[1]))

    M.reset_memory()
    try:
        M._get_memory()
    finally:
        M.reset_memory()
    assert order == ["ensure", "mem0"], f"建表没在 mem0 构造之前发生: {order}"

def test_mem0_embedding_routed_through_our_cache(monkeypatch):
    """mem0 的 embedding 必须走 `cache._embed`（同一份 lru_cache）。"""
    import starforge.core.cache as C
    import starforge.sources.memory as M

    class _FakeEmbeddings:
        def __init__(self, owner):
            self.owner = owner

        def create(self, *, model, input):
            self.owner.calls += 1
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[1.0, 0.0, 0.0])]
            )

    class _FakeEmbedClient:
        def __init__(self):
            self.calls = 0
            self.embeddings = _FakeEmbeddings(self)

    class _FakeMemory:
        class _Emb:
            embed = None
            embed_batch = None

        def __init__(self):
            self.embedding_model = self._Emb()

    client = _FakeEmbedClient()
    monkeypatch.setattr(M.store, "get_client", lambda: object())
    monkeypatch.setattr(M, "_ensure_collection", lambda _client: None)
    monkeypatch.setattr(M.Memory, "from_config",
                        staticmethod(lambda _cfg: _FakeMemory()))
    monkeypatch.setattr(C, "_get_embed_client", lambda: client)

    C._embed_cached.cache_clear()
    M.reset_memory()
    try:
        m = M._get_memory()
        m.embedding_model.embed("缓存探针文本", "search")
        hits_before = C._embed_cached.cache_info().hits
        m.embedding_model.embed("缓存探针文本", "search")     # 第二次
        assert C._embed_cached.cache_info().hits > hits_before, \
            "mem0 的 embedding 没走我们的缓存 —— 同一句话每轮要重复嵌入"
        assert client.calls == 1, \
            "缓存未生效，embedding 服务被重复调用"
    finally:
        M.reset_memory()
        C._embed_cached.cache_clear()

def test_reset_memory_clears_ensured_cache(monkeypatch):
    """`reset_memory()` 必须清掉 `_ensured`，否则沙箱会静默测错配置。"""
    import starforge.sources.memory as M

    M._ensured.add("memq_some_fixed_name")
    try:
        M.reset_memory()
        assert "memq_some_fixed_name" not in M._ensured, \
            "reset_memory 没清 _ensured —— 同名沙箱再次进入时会跳过建表"
    finally:
        M._ensured.discard("memq_some_fixed_name")

def test_search_returns_data_under_memory_key():
    """结果正文的键是 `memory`，来自 payload 的 `data`。"""
    src = inspect.getsource(Memory._search_vector_store)
    assert 'payload.get("data")' in src or "payload['data']" in src, \
        "mem0 不再从 payload['data'] 取正文了 —— 存储契约变了，得重新核对"
