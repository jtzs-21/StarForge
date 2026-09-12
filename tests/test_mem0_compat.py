"""mem0 依赖面守卫（全部离线，不连 Milvus / 不调 LLM）。

**为什么单独一个文件**：2026-09-12 把记忆的写入与检索换回 mem0 之后，
我们对它有一批**静默失效**的假设 —— 它们不满足时不会抛异常，只会让行为悄悄变坏：

- 参数名猜错 → 关键字落进 `**kwargs` 被吞掉（`limit=` 就是这样死的）；
- 补丁打错对象 → 中文被英文词形还原截断，界面看到半句话；
- 读的字段名变了 → 记忆"消失"，但日志一片安静。

这些都得靠断言守住。mem0 升级后**先跑这个文件**，它红了再去看别处。
"""
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import mem0.memory.main as mem0_main  # noqa: E402
from mem0 import Memory  # noqa: E402

import starforge.memory  # noqa: E402,F401  —— 导入它才会打上下面那个补丁


# ── 补丁：中文不能被英文词形还原截断 ──────────────────────────────────────

def test_lemmatizer_patch_is_in_effect():
    """mem0 的 `lemmatize_for_bm25` 必须是恒等函数，否则中文会被截断。

    它把结果写进 `text_lemmatized`，而写入时用 `text_lemmatized or data` 填
    `text` 字段（`milvus.py:141`）—— 非空残片会**覆盖**正确正文，而 `text`
    正是 BM25 的索引字段与列表接口给界面看的字段。

    实测的截断（spaCy 英文模型只保留到第一个 ASCII 边界）：
      '观测木星前需让眼睛适应黑暗约 20 分钟，要用也请用红光手电'
        → '观测木星前需让眼睛适应黑暗约 20'

    **纯中文样本会返回空串（被 `or` 兜回原文，安全）**，所以只抽样纯中文会
    得出"没问题"的错结论 —— 这条测试刻意用**含数字**的样本。
    """
    sample = "观测木星前需让眼睛适应黑暗约 20 分钟，要用也请用红光手电"
    assert mem0_main.lemmatize_for_bm25(sample) == sample, \
        "补丁失效了：mem0 改了导入方式？中文记忆会在界面上被截断且不报错"


def test_lemmatizer_patch_targets_the_right_module():
    """补丁必须打在 `mem0.memory.main` 上，**打 `mem0.utils.lemmatization` 没用**。

    `main.py` 用的是 `from ...lemmatization import lemmatize_for_bm25`，
    名字绑定在它自己的模块命名空间里。这条测试锁住"我们打对了对象"这个前提。
    """
    assert "lemmatize_for_bm25" in vars(mem0_main), \
        "mem0.memory.main 里没有这个名字了 —— 它的导入方式变了，补丁需要重新对准"


# ── API 形状：参数名错了会被 kwargs 静默吞掉 ───────────────────────────────

def test_search_accepts_top_k_not_limit():
    """`search()` 的条数参数叫 `top_k`。

    传 `limit=` 不会报错 —— 它会落进 `**kwargs` 被吞掉，"超量召回"那行
    代码从未生效过，而且没有任何征兆。这个坑 2026-08-21 踩过一次，
    2026-09-11 剥离 mem0 后消失，2026-09-12 换回来又活了。
    """
    params = inspect.signature(Memory.search).parameters
    assert "top_k" in params, f"search 的条数参数改名了: {list(params)}"
    assert "filters" in params, "search 的过滤参数改名了"
    assert "threshold" in params, "search 的阈值参数改名了"
    assert "explain" in params, "search 的 explain 没了 —— 取不到 semantic_score"


def test_search_threshold_accepts_zero():
    """我们传 `threshold=0.0`（让 mem0 别按它默认的 0.1 抢先过滤）。

    mem0 校验的是 `0 <= threshold <= 1`，0.0 合法。若哪天改成开区间，
    传 0.0 会抛 ValueError —— 而那会让**所有**检索都降级为空。
    """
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
    """`_get_memory()` 必须**先建表**、再构造 mem0。

    为什么顺序要紧：mem0 的 `create_col` 建 `text` 字段时只给
    `enable_analyzer=True`、**不给 `analyzer_params`**
    （`mem0/vector_stores/milvus.py:97`）→ 中文不切词 → BM25 恒为 0。
    而且 `analyzer_params` 建完之后**不允许修改**（`alter_collection_field`
    明确拒绝），只能 drop 整个集合重建 —— 所以必须一次建对。

    **这个 bug 只在空 Milvus（全新部署）上出现**：已有集合的部署、
    冒烟、40 题测评全都测不出来 —— mem0 看到集合已存在会直接复用。
    2026-09-12 真的漏过一次（删 `_ensure_collection` 时把它唯一的调用方
    一起删了），这条测试就是那次留下的。
    """
    import starforge.memory as M

    class _FakeMemory:
        """够用的假 Memory：`_get_memory` 构造完会去覆盖 `embedding_model.embed`
        （见那里关于 embedding 缓存的说明），所以这里必须有一个真的 embedding_model。"""
        class _Emb:
            embed = None
            embed_batch = None
        embedding_model = _Emb()

    order: list[str] = []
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


def test_mem0_embedding_routed_through_our_cache():
    """mem0 的 embedding 必须走 `cache._embed`（同一份 lru_cache）。

    为什么值得一条测试：mem0 自带的 client **完全没有缓存**，实测同一句话连嵌 5 次是
    3.078 / 1.359 / 0.620 / 0.606 / 0.808 秒 —— 每次都真的走网络，而 DashScope 的
    延迟方差很大（0.6~5.5s）。而一轮 `load_memory` 里**同一句提问要被嵌两次**
    （`qa_get` 一次、`search_research` 内部一次）。

    实测收益：`load_memory` 6~7.5s → 1.3~1.7s，用户侧**首字 8s → 2s**。
    这个补丁一旦失效（mem0 换了 embedding 模型类的结构），表现是"问候又变慢"，
    **不会报错** —— 所以要有测试钉住。
    """
    import starforge.memory as M
    from starforge.cache import _embed_cached

    _embed_cached.cache_clear()
    m = M._get_memory()
    m.embedding_model.embed("缓存探针文本", "search")
    hits_before = _embed_cached.cache_info().hits
    m.embedding_model.embed("缓存探针文本", "search")     # 第二次
    assert _embed_cached.cache_info().hits > hits_before, \
        "mem0 的 embedding 没走我们的缓存 —— 同一句话每轮要重复嵌入"
    M.reset_memory()


def test_reset_memory_clears_ensured_cache(monkeypatch):
    """`reset_memory()` 必须清掉 `_ensured`，否则沙箱会静默测错配置。

    `_ensured` 记的是"这个集合名已经建过了"。沙箱退出时会 **drop 掉自己的集合**，
    但名字还留在 `_ensured` 里 —— 同一个名字再次进沙箱时，`_ensure_collection`
    会以为建过了而**跳过**，于是 mem0 懒建一个**不带中文 analyzer** 的表，
    那一轮测评就测的是错的配置，而且不会有任何报错。

    沙箱名通常带时间戳（`memq_{timestamp}`），但测试与调试里用的是固定名
    （如 `memq_test_scope`），所以这条不是理论风险。
    """
    import starforge.memory as M

    M._ensured.add("memq_some_fixed_name")
    try:
        M.reset_memory()
        assert "memq_some_fixed_name" not in M._ensured, \
            "reset_memory 没清 _ensured —— 同名沙箱再次进入时会跳过建表"
    finally:
        M._ensured.discard("memq_some_fixed_name")


def test_search_returns_data_under_memory_key():
    """结果正文的键是 `memory`，来自 payload 的 `data`。

    顺带解释一件容易踩的事：**`data` 为空时 mem0 会直接跳过那条候选**
    （`main.py:1702` 的 `if not payload.get("data"): continue`）。
    我们 196 条历史记忆原本没有 `data` 键，2026-09-12 用
    `backfill_memory_metadata.py` 回填过 —— 将来若有写入路径绕过 mem0，
    记得同步补 `data`，否则那些记忆对 mem0 **完全隐形且不报错**。
    """
    src = inspect.getsource(Memory._search_vector_store)
    assert 'payload.get("data")' in src or "payload['data']" in src, \
        "mem0 不再从 payload['data'] 取正文了 —— 存储契约变了，得重新核对"
