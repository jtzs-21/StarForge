"""基础设施：与业务无关的通用能力，任何一层都可以依赖它们。

cache.py               Redis 缓存 + 语义缓存
store.py               会话历史持久化
textutil.py            文本/JSON 处理（含给模型输出用的容错 JSON 解析）
exception_handlers.py  FastAPI 异常 → 统一响应
"""
