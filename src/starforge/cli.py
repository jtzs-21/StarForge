import typer
from rich.console import Console
from rich.markdown import Markdown

from starforge.config import settings
from starforge.logging import setup_logging
from starforge.agent import build_research_agent


#app：CLI 应用本体，所有命令都注册到它上面
app = typer.Typer(help="StarForge：太空研究 Agent 平台")
console = Console()


#@app.command() 把这个函数注册成一条命令
@app.command()
def research(topic: str):
    """对一个太空主题进行深度研究，输出 Markdown 报告。"""
    setup_logging(settings.log_level)
    agent = build_research_agent()
    console.print(f"[bold blue]主题：[/bold blue]{topic}")
    result = agent.invoke({"messages": [{"role": "user", "content": topic}]})
    for msg in reversed(result["messages"]):
        if msg.type == "ai" and msg.content:
            console.print(Markdown(str(msg.content)))
            return


if __name__ == "__main__":
    app()
