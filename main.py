# 本模块的文档字符串用 raw 字符串（前缀 r）写：路径里的 \S 否则会被 Python
# 当成非法转义序列并报警告。
r"""StarForge 启动入口：python main.py

    .venv\Scripts\python.exe main.py

    http://127.0.0.1:8000/

FastAPI 一个服务同时提供前端（GET /，来自 web/dist 的构建产物）和 API（/api/*）。
前端改了要先构建：cd web && npm run build
"""
import uvicorn


def run():
    """启动 FastAPI 服务（带热加载），浏览器访问 http://127.0.0.1:8000/ 即前端。"""
    try:
        uvicorn.run("starforge.api:app", host="127.0.0.1", port=8000, reload=True)
    except KeyboardInterrupt:
        print("\n服务已停止。")


if __name__ == "__main__":
    run()
