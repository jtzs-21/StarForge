"""把历史事件日志修复成合法 JSONL（一次性维护脚本）。

旧版本给事件行挂了 `2026-11-09 16:16:23 [INFO] ` 这样的文本前缀，
导致 json.loads 逐行失败。本脚本剥掉前缀、丢掉解析不了的行。

用法：
    python scripts/fix_event_log.py --dry-run   # 只报告
    python scripts/fix_event_log.py             # 写出 .repaired 文件

不原地覆盖：这个文件可能是唯一的历史数据来源，确认后再自行替换。
"""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path


def default_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "logs" / "starforge.events.jsonl"


def repair(src: Path, dst: Path | None) -> tuple[int, int, int]:
    """剥掉文本前缀，指定目标时写回合法 JSONL。返回 (保留, 丢弃, 原有)。"""
    kept = dropped = total = 0
    with src.open(encoding="utf-8", errors="replace") as fin, (
        dst.open("w", encoding="utf-8") if dst is not None else nullcontext()
    ) as fout:
        for raw in fin:
            line = raw.strip()
            if not line:
                continue
            total += 1
            brace = line.find("{")
            if brace > 0:
                line = line[brace:]
            try:
                obj = json.loads(line)
            except (ValueError, TypeError):
                dropped += 1
                continue
            if not isinstance(obj, dict):
                dropped += 1
                continue
            if fout is not None:
                fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            kept += 1
    return kept, dropped, total


def main() -> int:
    ap = argparse.ArgumentParser(description="把历史事件日志修成合法 JSONL")
    ap.add_argument("--path", default=None, help="事件日志路径")
    ap.add_argument("--dry-run", action="store_true", help="只统计，不写文件")
    ap.add_argument("--in-place", action="store_true",
                    help="确认无误后，用修复结果直接替换原文件")
    args = ap.parse_args()

    src = Path(args.path) if args.path else default_path()
    if not src.exists():
        print(f"找不到文件: {src}")
        return 1

    dst = src.with_suffix(src.suffix + ".repaired")
    kept, dropped, total = repair(src, None if args.dry_run else dst)

    print(f"源文件: {src}")
    print(f"总行数: {total} · 保留 {kept} · 丢弃 {dropped}")

    if args.dry_run:
        print("（dry-run，未写文件）")
        return 0

    if args.in_place:
        backup = src.with_suffix(src.suffix + ".bak")
        src.replace(backup)
        dst.replace(src)
        dst.unlink(missing_ok=True)
        print(f"已原地替换（备份: {backup}）")
        return 0

    print(f"已写出: {dst}")
    print("确认无误后加 --in-place 替换原文件。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
