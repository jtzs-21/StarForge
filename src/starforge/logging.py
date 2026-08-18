import logging
import sys  #系统相关，用来访问标准输出流


def setup_logging(level: str = "INFO") -> None:
    # Windows 控制台默认 GBK，强制 UTF-8 避免中文输出乱码
    for stream in (sys.stdout, sys.stderr):   #遍历两个"输出流"（stdout=正常输出，stderr=错误输出）。
        if hasattr(stream, "reconfigure"):   #hasattr = "has attribute"（有没有这个能力）。reconfigure 是重新设置编码的方法。判断"这个流有没有重新配置的能力"
            stream.reconfigure(encoding="utf-8")
    #一次性全局配置：告诉 logging"以后按这个规矩输出"
    logging.basicConfig(
        #getattr(logging, "INFO", ...) 是"去 logging 模块里取名为 INFO 的那个值"，找不到就用 logging.INFO 兜底
        level=getattr(logging, level.upper(), logging.INFO),   #level.upper() 把字符串变大写
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )
