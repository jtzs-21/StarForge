"""LangSmith 同步实验执行器：本地数据、受控并发、重复运行，不上传。"""

import hashlib
import importlib.metadata
import json
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from starforge.eval.judgemodel import CRITERIA_VERSION


def json_value(value):
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    return value


def case_dict(case):
    return json_value(asdict(case))


def build_metadata(cases, **options):
    from starforge.config import settings

    root = Path(__file__).resolve().parents[3]
    dataset_hash = hashlib.sha256(json.dumps([case_dict(c) for c in cases],
                                 ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    digest = hashlib.sha256()
    source_files = sorted((root / "src").rglob("*.py")) + [root / "pyproject.toml"]
    lockfile = root / "uv.lock"
    if lockfile.is_file():
        source_files.append(lockfile)
    for path in source_files:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    criteria = hashlib.sha256()
    for name in ("judge.py", "judgemodel.py", "trajectory.py"):
        criteria.update((Path(__file__).parent / name).read_bytes())
    judge_config = hashlib.sha256(json.dumps({"model": settings.judge_model,
        "base_url": settings.judge_base_url, "temperature": 0, "max_tokens": 8192,
        "max_retries": 2}, sort_keys=True).encode()).hexdigest()
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                  text=True, check=True, timeout=5).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=normal"],
                                   cwd=root, capture_output=True, text=True,
                                   check=True, timeout=5).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        revision, dirty = "unknown", None
    dependencies = {}
    for package in ("langchain", "langgraph", "langsmith", "agentevals", "openevals"):
        try:
            dependencies[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            dependencies[package] = "not-installed"
    return {"schema_version": 2, "started_at": datetime.now().astimezone().isoformat(),
            "criteria_version": CRITERIA_VERSION, "dataset_hash": dataset_hash,
            "criteria_hash": criteria.hexdigest(), "judge_config_hash": judge_config,
            "source_hash": digest.hexdigest(), "git_revision": revision, "git_dirty": dirty,
            "models": {"agent": settings.deepseek_model, "judge": settings.judge_model},
            "dependencies": dependencies, "num_cases": len(cases),
            "execution": "langsmith.evaluate.local", "upload_results": False, **options}


def feedback(outputs):
    values = [{"key": "behavior_pass", "score": bool(outputs["behavior_pass"])},
              {"key": "content_pass", "score": bool(outputs["content_pass"])},
              {"key": "quality_completed", "score": outputs["quality_status"] == "completed"}]
    if outputs.get("quality_score") is not None:
        values.append({"key": "quality", "score": outputs["quality_score"]})
    return {"results": values}


def summary_feedback(runs, examples):
    outputs = [r.outputs for r in runs if r.outputs]
    n = len(outputs)
    values = [{"key": "behavior_pass_rate", "score": sum(r["behavior_pass"] for r in outputs) / n if n else 0},
              {"key": "gate_pass_rate", "score": sum(r["overall_pass"] for r in outputs) / n if n else 0}]
    eligible = [r for r in outputs if not r["case"].get("must_refuse")]
    if eligible:
        values.append({"key": "quality_coverage", "score": sum(r["quality_status"] == "completed"
                                                    for r in eligible) / len(eligible)})
    return values


def run_local_experiment(target, cases, *, repeat, concurrency, metadata):
    from langsmith import Client, evaluate, tracing_context
    from langsmith.schemas import Example, LangSmithInfo

    dataset_id = uuid5(NAMESPACE_URL, "starforge:" + metadata["dataset_hash"])
    examples = [Example(id=uuid5(dataset_id, c.id), dataset_id=dataset_id,
                        created_at=datetime.now(timezone.utc),
                        inputs={"case_id": c.id, "question": c.question},
                        outputs=case_dict(c), metadata={"category": c.category}) for c in cases]
    # SDK 会探测 server info；显式提供它，保证本地模式连能力查询也不发请求。
    client = Client(api_url="http://localhost:19840", api_key="local-evaluation",
                    auto_batch_tracing=False, info=LangSmithInfo())
    summary = []

    def summarize(runs, examples):
        values = summary_feedback(runs, examples)
        summary.extend(values)
        return {"results": values}

    def local_target(inputs):
        # LangChain tracer 不遵循 SDK 的 local 模式；正文与子调用由本地 callbacks 采集。
        with tracing_context(enabled=False, client=client):
            return target(inputs)

    try:
        with tracing_context(enabled="local", client=client):
            experiment = evaluate(local_target, data=examples, evaluators=[feedback],
                                  summary_evaluators=[summarize],
                                  max_concurrency=concurrency, num_repetitions=repeat,
                                  upload_results=False, client=client, metadata=metadata,
                                  experiment_prefix="starforge-local")
            results = []
            for row in experiment:
                run = row["run"]
                if run.error or not run.outputs:
                    raise RuntimeError(f"测评执行器失败：{run.error or '无结果'}")
                result = run.outputs
                evaluations = row["evaluation_results"]["results"]
                if not evaluations or any((f.extra or {}).get("error") for f in evaluations):
                    raise RuntimeError("官方评估器执行失败，拒绝把缺失指标视为成功")
                result["run_id"] = str(run.id)
                result["example_id"] = str(row["example"].id)
                result["feedback"] = [f.model_dump(mode="json") for f in evaluations]
                results.append(result)
            return results, {"name": experiment.experiment_name, "backend": "langsmith",
                             "upload_results": False,
                             "summary": summary}
    finally:
        client.close()
