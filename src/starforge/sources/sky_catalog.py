"""内置天体目录：把 stars/dso/solar 读进内存并建立「名字 → 天体」索引。"""

import json
import threading
from bisect import bisect_left
from pathlib import Path

from starforge.sources.sky_names import normalize

DATA_DIR = Path(__file__).resolve().parent.parent / "catalog"


def _read_jsonl(path: Path) -> list[dict]:
    """读 JSONL，空行跳过。"""
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class SkyCatalog:
    """三份目录的合并索引；同一写法指向多个天体时全部保留，交给上层判定歧义。"""

    def __init__(self, root: Path = DATA_DIR):
        self.stars = _read_jsonl(root / "stars.jsonl")
        self.dsos = _read_jsonl(root / "dso.jsonl")
        self.solar = json.loads((root / "solar.json").read_text(encoding="utf-8"))["bodies"]

        self._index: dict[str, list[dict]] = {}
        for entry in self.solar:
            self._add({"kind": "planet", **entry}, entry["aliases"])
        for entry in self.stars:
            self._add({"kind": "star", **entry}, entry.get("aliases") or [])
        dso_by_id = {}
        for entry in self.dsos:
            record = {"kind": "dso", **entry}
            dso_by_id[entry["id"]] = record
            self._add(record, entry.get("aliases") or [])
        self._add_extra_aliases(root / "aliases.json", dso_by_id)
        self._add_smallbodies(root / "smallbodies.json")

        self.keys = sorted(self._index)
        self.fuzzy_keys = [k for k in self.keys if len(k) >= 3]
        self.aliases_by_entry: dict[int, list[str]] = {}
        for key, entries in self._index.items():
            for entry in entries:
                self.aliases_by_entry.setdefault(id(entry), []).append(key)

    def _add_smallbodies(self, path: Path) -> None:
        """小行星与彗星：只存查询参数，位置在观测时向历表服务要。"""
        if not path.exists():
            return
        for body in json.loads(path.read_text(encoding="utf-8"))["bodies"]:
            entry = {"kind": "smallbody", "zh": body["zh"], "name": body["name"],
                     "body_type": body["type"]}
            names = [body["zh"], *body.get("aliases", [])]
            self._add(entry, [normalize(n) for n in names])

    def _add_extra_aliases(self, path: Path, dso_by_id: dict[str, dict]) -> None:
        """把通俗叫法表挂到已加载的条目上。"""
        if not path.exists():
            return
        extra = json.loads(path.read_text(encoding="utf-8"))
        for target_id, names in extra.items():
            entry = dso_by_id.get(target_id)
            if entry is None:
                continue
            for name in names:
                self._add(entry, [normalize(name)])

    def _add(self, entry: dict, aliases: list[str]) -> None:
        for alias in aliases:
            bucket = self._index.setdefault(alias, [])
            if entry not in bucket:
                bucket.append(entry)

    def find(self, key: str) -> list[dict]:
        """精确命中，返回所有指向该写法的天体。"""
        return self._index.get(key, [])

    def prefix(self, key: str, limit: int = 200) -> list[dict]:
        """前缀命中，按亮度排序后返回去重的天体。"""
        if not key:
            return []
        matched: list[dict] = []
        for index in range(bisect_left(self.keys, key), len(self.keys)):
            candidate = self.keys[index]
            if not candidate.startswith(key):
                break
            matched.extend(self._index[candidate])
            if len(matched) >= limit:
                break
        return _dedupe(matched)


def _dedupe(entries: list[dict]) -> list[dict]:
    """按 (kind, 标识) 去重，亮的目标排前面。"""
    seen: dict[tuple, dict] = {}
    for entry in entries:
        seen.setdefault((entry["kind"], label_of(entry)), entry)
    return sorted(seen.values(), key=lambda e: (e.get("vmag") is None,
                                               e["vmag"] if e.get("vmag") is not None else 99))


def label_of(entry: dict) -> str:
    """天体的一句话称呼，用于候选列表与输出回显。"""
    if entry["kind"] == "planet":
        return entry["zh"]
    if entry["kind"] == "dso":
        return f"{entry['id']} {entry['zh']}" if entry.get("zh") else entry["id"]
    if entry["kind"] == "smallbody":
        return entry["zh"]
    return entry.get("zh") or entry.get("iau") or f"HIP {entry['hip']}"


_catalog: SkyCatalog | None = None
_catalog_lock = threading.Lock()


def get_catalog() -> SkyCatalog:
    """进程内单例，首次调用时加载。"""
    global _catalog
    if _catalog is None:
        with _catalog_lock:
            if _catalog is None:
                _catalog = SkyCatalog()
    return _catalog
