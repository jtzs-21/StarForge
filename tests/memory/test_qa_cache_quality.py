import json

import pytest

from starforge.config import settings
from starforge.core import cache as C
from starforge.orchestration import multiagent as MA
from starforge.sources import memory as M


QUERY = "合成问题"
REPHRASED = "合成改写"
USER = "qa-quality-user"


@pytest.fixture
def recall_rows(redis_cache, monkeypatch, tmp_path):
    monkeypatch.setattr(M, "DB_PATH", tmp_path / "memory.db")
    monkeypatch.setattr(C, "_embed", lambda q: [0.8, 0.6, 0.0] if q == REPHRASED else [1.0, 0.0, 0.0])
    rows = [{"id": "first", "topic": "首条主题", "text": "记忆正文\n- 正文里的清单",
             "metadata": {"sources": ["https://example.invalid/memory"]},
             "cosine": None, "sparse_rank": 1, "rank_score": 0.03}]
    monkeypatch.setattr(M, "hybrid_recall", lambda *args, **kwargs: list(rows))
    return rows


def load(query=QUERY):
    state = MA.AgentState(request=query, user_id=USER, next="research")
    result = MA.load_memory_node(state)
    return result, MA.route_after_compose(state.model_copy(update=result))


@pytest.mark.parametrize(("score", "expected_route"), [
    (None, "reviewer"),
    (0.91, "memory_postprocess"),
], ids=["lexical-only", "dense-evidence"])
def test_qa_preserves_evidence_confidence_and_reviewer_route(recall_rows, monkeypatch, score, expected_route):
    recall_rows.append({"id": "second", "topic": "次条主题", "text": "次条正文",
                        "cosine": score, "sparse_rank": 2, "rank_score": 0.02})

    cold = load()

    def unexpected_recall(*args, **kwargs):
        pytest.fail("Warm QA lookups should reuse the original evidence without retrieving again")

    monkeypatch.setattr(MA, "search_research", unexpected_recall)
    exact = load()
    semantic = load(REPHRASED)

    assert cold[0]["memory_high"] is (score is not None)
    assert [result[0]["memory_high"] for result in (exact, semantic)] == [cold[0]["memory_high"]] * 2
    assert [result[1] for result in (cold, exact, semantic)] == [expected_route] * 3
    cached = C.qa_get(USER, REPHRASED, deletion_revision=0)
    assert cached["sim"] == pytest.approx(0.8)
    assert cached["memory_score"] == (score or 0.0)


def test_qa_preserves_hit_count_and_selected_memory(recall_rows):
    cold, _ = load()
    recall_rows.clear()
    expected = {"memory_text": "- 记忆正文\n- 正文里的清单",
                "memory_hits": 1, "old_topic": "首条主题", "old_memory": "记忆正文\n- 正文里的清单",
                "memory_high": False}

    assert cold == expected
    for query in (QUERY, REPHRASED):
        result, _ = load(query)
        assert result == expected


def test_qa_injects_live_search_reference_once_per_turn(recall_rows):
    C.semantic_set(QUERY, "合成搜索材料一", 3600)

    for query in (QUERY, QUERY, REPHRASED, QUERY):
        result, _ = load(query)
        assert result["memory_text"].count("合成搜索材料一") == 1
        assert result["memory_text"].count('source="search_cache"') == 1


def test_qa_outlives_search_without_retaining_expired_reference(recall_rows, redis_cache):
    r, _ = redis_cache
    C.semantic_set(QUERY, "已过期搜索材料", 3600)
    assert "已过期搜索材料" in load()[0]["memory_text"]
    qa_key = C._record_key("qa", USER, QUERY, deletion_revision=0)
    search_key = C._record_key("semantic", settings.user_id, QUERY)
    assert r.expires[qa_key] > r.expires[search_key]
    r.expires[search_key] = 0.0
    recall_rows.clear()

    for query in (QUERY, REPHRASED):
        assert load(query)[0]["memory_text"] == "- 记忆正文\n- 正文里的清单"

    C.semantic_set(REPHRASED, "刷新后搜索材料", 3600)
    for query in (REPHRASED, QUERY, REPHRASED):
        text = load(query)[0]["memory_text"]
        assert "已过期搜索材料" not in text
        assert text.count("刷新后搜索材料") == 1


@pytest.mark.parametrize("query", [QUERY, REPHRASED], ids=["exact", "semantic"])
def test_qa_ignores_old_strong_records_with_unverifiable_evidence(recall_rows, redis_cache, query):
    r, _ = redis_cache
    old_scope = f"{C._key_hash(USER)}_strong_0"
    old_key = f"{C._prefix()}qa:{old_scope}:{C._key_hash(QUERY)}"
    r.data[old_key] = {
        "kind": "qa", "scope": old_scope, "has_vector": "1", "emb": C._vector(QUERY),
        "topics": C._key_hash("旧主题"),
        "body": json.dumps({"query": QUERY, "memory_text": "- 旧条目\n旧搜索材料",
                            "old_memory": "旧条目", "old_topic": "旧主题", "topics": ["旧主题"]}),
    }

    assert load(query)[0]["memory_text"] == "- 记忆正文\n- 正文里的清单"
    assert old_key in r.data
