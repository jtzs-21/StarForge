"""独立检查 APOD 数据链路，不调用模型或记忆库。"""

import argparse
import logging
import os
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="检查最新或指定日期 APOD，只访问数据源")
    parser.add_argument("--date", default="", help="YYYY-MM-DD；省略表示最新可用")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    logging.getLogger("starforge").addHandler(logging.NullHandler())
    os.chdir(root)
    sys.path.insert(0, str(root / "src"))
    from starforge.sources.nasa import apod, close_client
    from starforge.core.redact import redact
    try:
        print(apod(args.date))
        return 0
    except Exception as exc:
        print(f"APOD 检查失败：{redact(exc)}", file=sys.stderr)
        return 1
    finally:
        close_client()


if __name__ == "__main__":
    raise SystemExit(main())
