"""StarForge 统一启动入口：python main.py [web|api]

- 默认（无参数）→ 启动 Streamlit Web 界面（主入口）
.venv\Scripts\python.exe main.py

- .venv\Scripts\python.exe main.py api → 启动 FastAPI 后端服务
"""
import subprocess
import sys


def run_web():
    """启动 Streamlit Web 界面（浏览器交互）。"""
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])


def run_api():
    """启动 FastAPI 后端服务（程序接口）。"""
    import uvicorn
    uvicorn.run("starforge.api:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "web"
    if mode == "api":
        run_api()
    else:
        run_web()
