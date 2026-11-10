"""离线缓存测试的存储替身；Lua 与真实索引另由集成测试验证。"""
import fnmatch
import json
import re
import time

import numpy as np
from redisvl.query import CountQuery, VectorQuery


class FakeRedis:
    def __init__(self):
        self.data = {}
        self.expires = {}
        self.set_calls = []
        self.calls = []
        self.batches = []

    def _read(self, key):
        if self.expires.get(key, float("inf")) <= time.monotonic():
            self.data.pop(key, None)
        return self.data.get(key)

    def get(self, key):
        self.calls.append(("get", key))
        return self._read(key)

    def set(self, key, value, ex=None):
        self.data[key] = value
        self.set_calls.append((key, ex))
        if ex is not None:
            self.expires[key] = time.monotonic() + ex
        return True

    def hget(self, key, field):
        self.calls.append(("hget", key, field))
        return (self._read(key) or {}).get(field)

    def eval(self, script, numkeys, key, *args):
        self.calls.append(("eval", key))
        ttl = int(args[0])
        if "'has_vector'" in script:
            fields = dict(zip(args[1::2], args[2::2]))
            self.data.setdefault(key, {}).update(fields)
            if fields["has_vector"] == "0":
                self.data[key].pop("emb", None)
            self.expires[key] = time.monotonic() + ttl
        else:
            raw, source = args[1:]
            old = self._read(key)
            if old and source == "search" and json.loads(old)["source"] == "fetch":
                return 0
            self.set(key, raw, ex=ttl)
        return 1

    def unlink(self, *keys):
        count = sum(k in self.data for k in keys)
        for key in keys:
            self.data.pop(key, None)
            self.expires.pop(key, None)
        return count

    def scan_iter(self, match, count=None):
        self.calls.append(("scan", match, count))
        return iter(k for k in list(self.data) if fnmatch.fnmatchcase(k, match))

    def pipeline(self, transaction=False):
        outer = self

        class Pipe:
            def __init__(self):
                self.queued = []

            def __getattr__(self, name):
                def queue(*args, **kwargs):
                    self.queued.append((name, args, kwargs))
                    return self
                return queue

            def execute(self):
                outer.batches.append(len(self.queued))
                return [getattr(outer, name)(*args, **kwargs)
                        for name, args, kwargs in self.queued]

        return Pipe()


class FakeIndex:
    def __init__(self, r, prefix):
        self.r, self.prefix = r, prefix
        self.queries = []

    def query(self, query):
        self.queries.append(query)
        tags = re.findall(r"@(\w+):\{([^}]+)\}", str(query._filter_expression))
        rows = [(k, v) for k, v in list(self.r.data.items())
                if k.startswith(self.prefix) and isinstance(v, dict)
                and self.r._read(k) is not None
                and all(value in v.get(field, "").split(",") for field, value in tags)]
        if isinstance(query, CountQuery):
            return len(rows)
        if isinstance(query, VectorQuery):
            vector = np.frombuffer(query._vector, dtype="float32")
            hits = []
            for key, data in rows:
                other = np.frombuffer(data["emb"], dtype="float32")
                sim = float(np.dot(vector, other) / (np.linalg.norm(vector) * np.linalg.norm(other)))
                hits.append({"id": key, "body": data.get("body"), "vector_distance": 1 - sim})
            return sorted(hits, key=lambda h: h["vector_distance"])[:query._num_results]
        return [{"id": k} for k, _ in rows][:query._num_results]
