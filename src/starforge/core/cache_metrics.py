"""有界的进程内缓存指标；结构化日志可汇总多个 worker。"""

import math
import threading
from collections import Counter, deque
from contextlib import contextmanager
from time import perf_counter

from starforge.middleware.logger import log_event

_lock = threading.Lock()
_counts: dict[str, Counter] = {}
_times: dict[str, deque] = {}
_bytes: Counter = Counter()
_WINDOW = 1024


@contextmanager
def observe(layer: str, operation: str):
    started = perf_counter()
    event = {"outcome": "miss", "bytes": 0}
    try:
        yield event
    except Exception:
        event["outcome"] = "error"
        raise
    finally:
        elapsed = (perf_counter() - started) * 1000
        key = f"{layer}.{operation}"
        with _lock:
            _counts.setdefault(key, Counter())[event["outcome"]] += 1
            _times.setdefault(key, deque(maxlen=_WINDOW)).append(elapsed)
            _bytes[key] += event.get("bytes", 0)
        log_event("cache", f"[cache] {layer} {operation} → {event['outcome']} | "
                  f"{elapsed:.3f}ms | {event.get('bytes', 0)}B",
                  layer=layer, operation=operation,
                  ms=round(elapsed, 3), **event)


def snapshot() -> dict:
    with _lock:
        result = {}
        for key, counts in _counts.items():
            times = sorted(_times[key])
            result[key] = {
                "counts": dict(counts), "bytes": _bytes[key],
                "latency_ms": {
                    f"p{p}": round(times[max(0, math.ceil(len(times) * p / 100) - 1)], 3)
                    for p in (50, 95, 99)
                },
                "window_samples": len(times),
            }
        return {"scope": "process", "latency_window": _WINDOW, "operations": result}
