"""通过 LangChain 原生 callbacks 收集本次运行证据；只存本地评测结果。"""

import json
import threading
import time
from collections.abc import Mapping

from langchain_core.callbacks import BaseCallbackHandler
from starforge.tools.contract import is_failure


def serializable(value):
    if hasattr(value, "model_dump"):
        return serializable(value.model_dump())
    if isinstance(value, Mapping):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serializable(v) for v in value]
    return value if isinstance(value, (str, int, float, bool, type(None))) else str(value)


class EvaluationCapture(BaseCallbackHandler):
    # 回调直接运行，避免异步 executor 排序与任务结束时未处理完的回调。
    run_inline = True
    raise_error = True

    def __init__(self):
        self.tools: list[dict] = []
        self.models: list[dict] = []
        self.spans: list[dict] = []
        self.memories: list[str] = []
        self._runs: dict[str, tuple[dict, float]] = {}
        self._lock = threading.RLock()

    def _start(self, kind, name, run_id, parent_run_id, metadata=None, **values):
        record = {"run_id": str(run_id), "parent_run_id": str(parent_run_id or ""),
                  "name": name, "status": "running", "elapsed_s": None,
                  "node": (metadata or {}).get("langgraph_node", ""), **values}
        with self._lock:
            getattr(self, kind).append(record)
            self._runs[str(run_id)] = (record, time.monotonic())

    def _end(self, run_id, *, error=None, **values):
        with self._lock:
            item = self._runs.pop(str(run_id), None)
            if item:
                record, started = item
                record.update(status="failed" if error else "completed",
                              elapsed_s=round(time.monotonic() - started, 4), **values)
                if error:
                    record["error"] = str(error)

    def capture_memory(self, value):
        if isinstance(value, Mapping):
            text = value.get("memory_text")
        else:
            text = getattr(value, "memory_text", None)
        if isinstance(text, str) and text.strip():
            with self._lock:
                if text not in self.memories:
                    self.memories.append(text)

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None,
                       metadata=None, name=None, **kwargs):
        self._start("spans", name or (serialized or {}).get("name", "chain"),
                    run_id, parent_run_id, metadata)

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        # 专家 context 还可能包含其他专家的生成内容，仅采用加载阶段的原始记忆。
        with self._lock:
            item = self._runs.get(str(run_id))
            if item and item[0]["name"] == "safety_gate":
                self.capture_memory(outputs)
        self._end(run_id)

    def on_chain_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=error)

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None,
                      inputs=None, metadata=None, **kwargs):
        args = inputs
        if args is None:
            try:
                args = json.loads(input_str)
            except (ValueError, TypeError):
                args = {"input": input_str}
        self._start("tools", (serialized or {}).get("name", ""), run_id,
                    parent_run_id, metadata, args=serializable(args))

    def on_tool_end(self, output, *, run_id, **kwargs):
        content = getattr(output, "content", output)
        failed = (getattr(output, "status", "") == "error"
                  or isinstance(content, str) and is_failure(content))
        self._end(run_id, error=str(content) if failed else None,
                  output=serializable(content))

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=error)

    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None,
                            metadata=None, **kwargs):
        self._start("models", (serialized or {}).get("name", "model"), run_id,
                    parent_run_id, metadata, messages=serializable(messages))

    def on_llm_end(self, response, *, run_id, **kwargs):
        generations = [g for group in response.generations for g in group]
        messages = [g.message for g in generations if hasattr(g, "message")]
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_read": 0}
        for message in messages:
            data = getattr(message, "usage_metadata", None) or {}
            usage["input_tokens"] += data.get("input_tokens", 0)
            usage["output_tokens"] += data.get("output_tokens", 0)
            usage["cache_read"] += (data.get("input_token_details") or {}).get("cache_read", 0)
        self._end(run_id, output=serializable(messages), usage=usage)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=error)

    @property
    def domain_tools(self):
        # 总指挥把专家包装成工具；专家的答复不能再次冒充原始事实证据。
        return [t for t in self.tools if not t["name"].startswith("transfer_to_")]

    @property
    def evidence(self):
        evidence, seen = [], set()
        for tool in self.domain_tools:
            if tool["status"] != "completed" or not tool.get("output"):
                continue
            text = tool["output"]
            if not isinstance(text, str):
                text = json.dumps(text, ensure_ascii=False)
            if text not in seen:
                evidence.append({"id": f"tool:{tool['run_id']}", "kind": "tool",
                                 "name": tool["name"], "content": text})
                seen.add(text)
        for i, text in enumerate(self.memories):
            if text not in seen:
                evidence.append({"id": f"memory:{i}", "kind": "memory", "content": text})
                seen.add(text)
        return evidence

    def as_dict(self):
        return {"tools": self.tools, "models": self.models, "spans": self.spans,
                "evidence": self.evidence,
                "usage": {key: sum(m.get("usage", {}).get(key, 0) for m in self.models)
                          for key in ("input_tokens", "output_tokens", "cache_read")}}
