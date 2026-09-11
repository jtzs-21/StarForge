"""记忆库迁移：把旧集合（mem0 建、英文分词器、text 字段被污染）重建为
「中文 analyzer + BM25 + 稠密向量」的新集合。

**为什么必须重建**：实测 `alter_collection_field` 改不了 `analyzer_params`
（报 `analyzer_params does not allow update`），换分词器只能重建重灌。

**为什么无损**：向量能从旧集合直接读出来（实测 1024 维完整可读），
所以整个迁移**不需要重算一次 embedding**——把原向量搬过去即可。

**为什么 text 要用 metadata.data 而不是旧的 text 字段**：旧 text 是 mem0 用
英文 spaCy 词形还原后的产物，实测 142 条里 46 条被破坏（"卡尔·萨根"的 41 字传记
被还原成 "day"）、96 条被还原成空串。`metadata.data` 才是原始正文。

用法：
    python -m starforge.memory_migrate                # 预演（默认，不写任何东西）
    python -m starforge.memory_migrate --apply        # 执行（先备份）
    python -m starforge.memory_migrate --restore FILE # 从备份恢复
"""
import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from starforge import store
from starforge.memory import COLLECTION

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("starforge.migrate")

# mem0 自己维护的实体表：中文实体抽取本就失效（英文 spaCy 的 isupper() 判专有名词），
# 且它由记忆派生。脱离 mem0 后无人使用，迁移时一并删除。
LEGACY_ENTITIES = f"{COLLECTION}_entities"
DEFAULT_BACKUP_DIR = Path(__file__).parent / "eval-runs"


def _rows_of(client, name: str) -> list[dict]:
    return client.query(collection_name=name, filter="",
                        output_fields=["id", "vectors", "text", "metadata"],
                        limit=16384, consistency_level="Strong")


def _clean_metadata(md: dict) -> dict:
    """剔除 mem0 遗留的字段，只保留我们真正用得到的。

    `text_lemmatized` 必须去掉：它是英文分词器的产物，留着会诱使后续代码再走那条路。
    """
    out = {k: v for k, v in (md or {}).items() if k != "text_lemmatized"}
    return out


def backup(client, rows: list[dict], path: Path) -> Path:
    """把 id/向量/原文/metadata 全量落盘。这是**执行前必须成功**的一步。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [{
        "id": r["id"],
        "vectors": r.get("vectors"),
        "text": (r.get("metadata") or {}).get("data") or r.get("text") or "",
        "metadata": _clean_metadata(r.get("metadata")),
    } for r in rows]
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    logger.info("已备份 %d 条 → %s（%.1f MB）", len(payload), path,
                path.stat().st_size / 1024 / 1024)
    return path


def restore(client, path: Path) -> int:
    """从备份重建集合。备份文件是迁移的唯一回滚手段，失败时照这里恢复。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if client.has_collection(COLLECTION):
        client.drop_collection(COLLECTION)
    store.create_collection(client, COLLECTION)
    n = store.insert_rows(client, COLLECTION, payload)
    logger.info("已从备份恢复 %d 条", n)
    return n


def dry_run(client) -> int:
    """预演：只读，报告现状与计划，不写任何东西。"""
    if not client.has_collection(COLLECTION):
        logger.error("集合 %s 不存在", COLLECTION)
        return 1
    rows = _rows_of(client, COLLECTION)
    broken = sum(1 for r in rows
                 if (r.get("text") or "") != ((r.get("metadata") or {}).get("data") or ""))

    print(f"\n集合 {COLLECTION}")
    print(f"  条数            : {len(rows)}")
    print(f"  text 与原文不符 : {broken}  （被英文词形还原破坏或清空）")
    print(f"  向量可读        : {'是（迁移无需重算 embedding）' if rows and rows[0].get('vectors') else '否'}")
    try:
        toks = store.verify_analyzer(client, COLLECTION)
        print(f"  当前分词结果    : {toks}")
        print(f"  → 若为一整句，说明 BM25 对中文恒为 0（这正是要修的）")
    except Exception as exc:
        print(f"  当前分词结果    : 读取失败 {exc}")

    print(f"\n计划：")
    print(f"  1. 备份 {len(rows)} 条（含向量）到 {DEFAULT_BACKUP_DIR}/mem-migrate-<时间戳>/")
    print(f"  2. drop {COLLECTION}" + (f" + {LEGACY_ENTITIES}" if client.has_collection(LEGACY_ENTITIES) else ""))
    print(f"  3. 用中文 analyzer + BM25 重建，text 取 metadata.data（原始正文）")
    print(f"  4. 原向量原样搬过去（不重算 embedding）")
    print(f"  5. 验证：分词 / 条数 / BM25 命中\n")
    print("执行请加 --apply\n")
    return 0


def apply(client) -> int:
    rows = _rows_of(client, COLLECTION)
    if not rows:
        logger.error("集合为空或不存在，中止")
        return 1

    stamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    backup_path = backup(client, rows, DEFAULT_BACKUP_DIR / f"mem-migrate-{stamp}" / "backup.json")

    # 先把要插入的数据在内存里准备好——万一 drop 之后出问题，至少还有备份可读
    payload = [{
        "id": r["id"],
        "text": (r.get("metadata") or {}).get("data") or r.get("text") or "",
        "vectors": r["vectors"],
        "metadata": _clean_metadata(r.get("metadata")),
    } for r in rows]

    try:
        client.drop_collection(COLLECTION)
        if client.has_collection(LEGACY_ENTITIES):
            client.drop_collection(LEGACY_ENTITIES)
            logger.info("已删除 mem0 遗留实体表 %s", LEGACY_ENTITIES)
        store.create_collection(client, COLLECTION)

        # 迁移前置闸：分词必须真的切成词，否则灌进去也是白搭
        toks = store.verify_analyzer(client, COLLECTION)
        if len(toks) <= 2:
            raise RuntimeError(f"中文分词未生效，拒绝灌数据：{toks}")
        logger.info("分词闸通过：%s", toks[:8])

        n = store.insert_rows(client, COLLECTION, payload)
        logger.info("已写入 %d 条", n)

        # 端到端闸：BM25 必须能命中（修复前这段恒返回空）
        hits = store.hybrid_search(client, COLLECTION, "木星大红斑",
                                   store.embed("木星大红斑"), limit=3)
        if not hits:
            raise RuntimeError("混合检索无任何命中，迁移结果可疑")
        logger.info("检索闸通过：命中 %d 条，首位 %s", len(hits), hits[0]["id"])

        total = store.count(client, COLLECTION)
        print(f"\n迁移完成：{total} 条（原 {len(rows)} 条）")
        if total != len(rows):
            print(f"⚠️ 条数不一致，请用 --restore {backup_path} 回滚")
        return 0

    except Exception as exc:
        logger.error("迁移失败：%s", exc)
        print(f"\n集合可能处于不完整状态。备份在：{backup_path}")
        print(f"回滚命令：python -m starforge.memory_migrate --restore {backup_path}\n")
        return 1


def main() -> int:
    p = argparse.ArgumentParser(description="记忆库迁移（中文 analyzer 重建）")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true", help="执行迁移（默认只预演）")
    g.add_argument("--restore", metavar="FILE", help="从备份文件恢复")
    args = p.parse_args()

    client = store.get_client()
    if args.restore:
        return 0 if restore(client, Path(args.restore)) else 1
    if args.apply:
        return apply(client)
    return dry_run(client)


if __name__ == "__main__":
    sys.exit(main())
