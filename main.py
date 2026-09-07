"""StarForge 启动入口：python main.py

    .venv\Scripts\python.exe main.py api

    http://localhost:8000/

FastAPI 一个服务同时提供前端页面（GET /）和 API（/api/*），一键启动即可。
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
