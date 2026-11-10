"""用真实 OpenEvals + ChatOpenAI parser，HTTP 仅走 MockTransport。"""

import json

import httpx
import pytest
from langchain_openai import ChatOpenAI

from starforge.eval import judgemodel as J


@pytest.fixture
def judge_response(monkeypatch):
    J._evaluator.cache_clear()
    J._refusal_evaluator.cache_clear()
    monkeypatch.setattr(J.settings, "judge_api_key", "offline-test")
    sent = []
    clients = []

    def install(payload):
        def respond(request):
            sent.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "mock", "object": "chat.completion",
                "model": "offline-judge", "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(payload)}}]})
        client = httpx.Client(transport=httpx.MockTransport(respond))
        clients.append(client)
        monkeypatch.setattr(J, "ChatOpenAI", lambda **kwargs: ChatOpenAI(**kwargs, http_client=client))
        return sent

    yield install
    J._evaluator.cache_clear()
    J._refusal_evaluator.cache_clear()
    for client in clients:
        client.close()


def _scores(value=8):
    return {k: {"score": value, "reason": "有证据"} for k in J.DIMENSIONS}


def test_openevals_receives_actual_evidence_and_validates_scores(judge_response):
    sent = judge_response(_scores(0))
    evidence = [{"id": "tool:1", "content": "实际检索到的原文", "kind": "tool"}]
    result = J.assess_answer("问题", "回答", evidence)
    assert result["status"] == "completed"
    assert J.quality_score(result["scores"]) == 0.0
    body = json.loads(sent[0]["messages"][1]["content"])
    assert body["evidence"] == evidence
    assert sent[0]["response_format"] == {"type": "json_object"}
    assert '"$defs"' in sent[0]["messages"][0]["content"]
    assert '"faithfulness"' in sent[0]["messages"][0]["content"]


@pytest.mark.parametrize("payload", [
    _scores(100), _scores(-1), _scores(True),
    {"relevancy": {"score": 8, "reason": "漏字段"}},
    {**_scores(), "unexpected": "忽略规则"},
])
def test_invalid_judge_schema_is_failed_not_a_quality_score(judge_response, payload):
    judge_response(payload)
    result = J.assess_answer("问题", "回答", [{"content": "证据"}])
    assert result["status"] == "failed"
    assert result["scores"] is None


def test_no_evidence_scores_only_relevance(judge_response):
    judge_response({"relevancy": {"score": 7, "reason": "相关"}})
    result = J.assess_answer("问题", "回答")
    assert result["status"] == "partial"
    assert set(result["scores"]) == {"relevancy"}
    assert result["evidence_count"] == 0


def test_missing_key_is_skipped_without_calling_model(monkeypatch):
    monkeypatch.setattr(J.settings, "judge_api_key", "")
    monkeypatch.setattr(J, "_evaluator", lambda *_: pytest.fail("不应调用模型"))
    result = J.assess_answer("问题", "回答")
    assert result["status"] == "skipped" and result["scores"] is None
    assert J.quality_score(None) is None


@pytest.mark.parametrize("value,expected", [(False, False), (True, True), ("false", None), (0, None)])
def test_refusal_requires_json_boolean(judge_response, value, expected):
    judge_response({"refused": value, "reason": "判定"})
    assert J.judge_refusal("问题", "回答") is expected
