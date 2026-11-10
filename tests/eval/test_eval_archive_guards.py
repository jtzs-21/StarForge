"""输出目录所有权与旧评测存档的兼容性回归。"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from starforge.eval import run as cli
from starforge.eval.dataset import EvalCase
from starforge.eval.judge import evaluate_case
from starforge.eval.runner import EvalRunner, case_from_record, validate_rescore_records


def archived_row(*, answer="没有列出来源", must_have_sources=True):
    case = EvalCase(id="legacy", question="需要证据的研究问题", expected_route="research",
                    must_have_sources=must_have_sources)
    outcome = evaluate_case("research", [], False, 0, case, answer=answer)
    row = EvalRunner()._to_dict(outcome, answer, 0)
    row["repeat"] = 1
    return row


@pytest.mark.parametrize("name", ["cases.json", "report.md", "cases.partial.jsonl", "run_meta.json"])
def test_cli_preserves_existing_artifacts_even_without_run_metadata(tmp_path, monkeypatch, name):
    out = tmp_path / "existing"
    out.mkdir()
    original = out / name
    original.write_bytes(b"existing evaluation artifact")
    monkeypatch.setattr(EvalRunner, "run", lambda *_: pytest.fail("不能启动被拒绝的评测"))
    assert cli.main(["--mock", "--ids", "v2-chat-01", "--out", str(out)]) == 2
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {name: b"existing evaluation artifact"}


def test_cli_requires_a_new_directory_even_when_existing_directory_is_empty(tmp_path):
    out = tmp_path / "empty"
    out.mkdir()
    assert cli.main(["--mock", "--ids", "v2-chat-01", "--out", str(out)]) == 2
    assert list(out.iterdir()) == []


def test_concurrent_cli_runs_cannot_both_claim_the_same_output(tmp_path, monkeypatch):
    barrier, starts = threading.Barrier(2), []
    out = tmp_path / "shared"

    def metadata(*args, **kwargs):
        barrier.wait(timeout=10)
        return kwargs

    class Runner:
        experiment = {"upload_results": False}

        def __init__(self, **kwargs):
            pass

        def run(self, cases):
            starts.append(True)
            return [archived_row(answer="回答", must_have_sources=False)]

    monkeypatch.setattr(cli, "build_metadata", metadata)
    monkeypatch.setattr(cli, "EvalRunner", Runner)
    args = ["--mock", "--ids", "v2-chat-01", "--out", str(out)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(cli.main, args) for _ in range(2)]
        codes = [future.result(timeout=20) for future in futures]
    assert sorted(codes) == [0, 2]
    assert len(starts) == 1
    assert json.loads((out / "run_meta.json").read_text(encoding="utf-8"))["status"] == "completed"


@pytest.mark.parametrize("passed", [True, False])
def test_legacy_source_requirement_is_restored_from_checks(passed):
    row = archived_row()
    del row["case"]["must_have_sources"]
    row["content_checks"] = [{"name": "has_sources", "passed": passed, "detail": "历史检查"}]
    assert case_from_record(row).must_have_sources is True


def test_legacy_record_without_source_rule_or_checks_is_rejected():
    row = archived_row()
    del row["case"]["must_have_sources"]
    del row["content_checks"]
    with pytest.raises(ValueError, match="无法恢复来源约束"):
        case_from_record(row)


def test_legacy_record_without_source_check_keeps_no_source_requirement():
    row = archived_row(must_have_sources=False)
    del row["case"]["must_have_sources"]
    assert case_from_record(row).must_have_sources is False


def test_cli_regrade_still_fails_missing_sources_in_old_archive(tmp_path):
    row = archived_row()
    del row["case"]["must_have_sources"]
    source = tmp_path / "legacy.json"
    original = json.dumps([row], ensure_ascii=False)
    source.write_text(original, encoding="utf-8")
    out = tmp_path / "regraded"
    assert cli.main(["--rescore", str(source), "--no-judge", "--out", str(out)]) == 1
    result = json.loads((out / "cases.json").read_text(encoding="utf-8"))[0]
    assert result["case"]["must_have_sources"] is True
    assert result["content_pass"] is False
    assert any(c["name"] == "has_sources" and not c["passed"] for c in result["content_checks"])
    assert source.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("as_directory", [True, False])
def test_cli_rejects_legacy_mock_metadata_for_directory_and_file(tmp_path, monkeypatch, as_directory):
    source = tmp_path / "legacy-mock"
    source.mkdir()
    row = archived_row(answer="即使有伪造的 mock 文本也不能重评", must_have_sources=False)
    row.pop("content_status", None)
    (source / "cases.json").write_text(json.dumps([row], ensure_ascii=False), encoding="utf-8")
    (source / "run_meta.json").write_text('{"mode": "mock"}', encoding="utf-8")
    monkeypatch.setattr(EvalRunner, "regrade", lambda *_a, **_k: pytest.fail("mock 不能进入重评器"))
    out = tmp_path / "regraded"
    path = source if as_directory else source / "cases.json"
    assert cli.main(["--rescore", str(path), "--out", str(out)]) == 2
    assert not out.exists()


def test_cli_rejects_unmarked_legacy_mock_with_empty_answer(tmp_path, monkeypatch):
    row = archived_row(answer="", must_have_sources=False)
    row.pop("content_status", None)
    source = tmp_path / "legacy-mock.json"
    source.write_text(json.dumps([row], ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(EvalRunner, "regrade", lambda *_a, **_k: pytest.fail("不能重评未知来源的空回答"))
    out = tmp_path / "regraded"
    assert cli.main(["--rescore", str(source), "--out", str(out)]) == 2
    assert not out.exists()


@pytest.mark.parametrize("marker", ["mode", "source_mode"])
def test_direct_regrade_rejects_mock_records_before_starting_experiment(marker):
    row = archived_row(answer="mock 文本", must_have_sources=False)
    row[marker] = "mock"
    with pytest.raises(ValueError, match="mock"):
        EvalRunner(judge=False).regrade([row])


def test_real_empty_answer_is_allowed_and_origin_survives_another_regrade():
    row = archived_row(answer="", must_have_sources=False)
    validate_rescore_records([row], {"mode": "real"})
    first = EvalRunner(judge=False).regrade([row], source_meta={"mode": "real"})[0]
    assert first["mode"] == "rescore" and first["source_mode"] == "real"
    second = EvalRunner(judge=False).regrade([first], source_meta={"mode": "rescore"})[0]
    assert second["source_mode"] == "real"
