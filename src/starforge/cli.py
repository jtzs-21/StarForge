import typer
from rich.console import Console
from rich.markdown import Markdown
import json

from starforge.config import settings
from starforge.logging import setup_logging
from starforge.agent import build_research_agent
from starforge.report import Report


#app：CLI 应用本体，所有命令都注册到它上面
app = typer.Typer(help="StarForge：太空研究 Agent 平台")
console = Console()


def _extract_json(text: str) -> str:
    """去掉模型输出里可能的 ```json 代码块包裹。"""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    return text.strip()


#@app.command() 把这个函数注册成一条命令
@app.command()
def research(topic: str):
    """对一个太空主题进行深度研究，输出结构化报告。"""
    setup_logging(settings.log_level)
    agent = build_research_agent()
    console.print(f"[bold blue]主题：[/bold blue]{topic}")
    result = agent.invoke({"messages": [{"role": "user", "content": topic}]})
    for msg in reversed(result["messages"]):
        if msg.type == "ai" and msg.content:
            data = json.loads(_extract_json(str(msg.content)))
            report = Report(**data)  # 第 2 课的 Pydantic 校验在此兑现
            console.print(f"[bold]报告主题：[/bold]{report.topic}")
            console.print(f"[bold]总览：[/bold]\n{report.summary}")
            for section in report.sections:
                console.print(f"\n[bold]## {section.heading}[/bold]\n{section.content}")
            console.print("\n[bold]来源：[/bold]")
            for src in report.sources:
                console.print(f"- {src}")
            return


if __name__ == "__main__":
    app()
