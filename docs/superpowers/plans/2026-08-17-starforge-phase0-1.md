# StarForge 阶段 0+1 实现计划：骨架 + 核心研究循环

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 搭建 StarForge 项目骨架，实现"主题 → 拆子问题 → 搜索 → 抓取 → 整合成 Markdown 报告"的最小可用研究 Agent（CLI 交互），作为第一个可演示里程碑。

**Architecture:** 阶段 0 建好项目结构（uv 包、配置、日志）；阶段 1 用手写"计划→执行→整合"循环实现单 Agent 研究流程——先理解 Agent 循环的本质，阶段 2 再用 LangGraph 状态化重构。搜索/抓取全部抽象成接口，便于测试与后续扩展。

**Tech Stack:** Python 3.14 + uv，langchain-deepseek（DeepSeek 模型）、tavily-python（搜索）、trafilatura + httpx（网页抓取）、pydantic-settings（配置）、typer + rich（CLI）、pytest（测试）。

**Spec:** [2026-08-17-starforge-design.md](../specs/2026-08-17-starforge-design.md) 的阶段 0 与阶段 1。

---

## 文件结构

```
pyproject.toml              # uv 项目配置（阶段0改名为 starforge）
.env                        # API keys（加入 .gitignore，不上传）
.env.example                # key 模板
.gitignore                  # 追加 .env
src/starforge/
  __init__.py               # 版本号
  config.py                 # pydantic-settings 加载配置
  logging.py                # 结构化日志
  cli.py                    # typer CLI 入口
  report.py                 # 数据模型：ResearchPlan / Note / Section / Report
  research.py               # 核心研究循环（plan → search → fetch → summarize → synthesize）
  tools/
    __init__.py
    search.py               # SearchProvider 抽象 + TavilyProvider + StubProvider
    fetch.py                # extract_text_from_html 纯函数 + fetch_text 网络封装
tests/
  conftest.py               # 测试路径配置
  test_report.py            # 报告模型
  test_search.py            # 搜索 provider
  test_fetch.py             # 抓取纯函数
  test_research.py          # 研究循环编排（Stub 全 mock）
```

各文件职责边界：`config.py` 只负责配置；`tools/` 只负责取回原始资料；`report.py` 定义数据结构；`research.py` 编排整个流程，是唯一与"Agent 逻辑"相关的文件。测试用 Stub 注入，不联网、不花钱。

---

## Task 1: 初始化 StarForge 项目（uv + 包结构）

**Files:**
- Modify: `pyproject.toml`
- Create: `src/starforge/__init__.py`, `.env.example`
- Modify: `.gitignore`

- [ ] **Step 1: 改写 `pyproject.toml`**

```toml
[project]
name = "starforge"
version = "0.1.0"
description = "StarForge：太空研究 Agent 平台 —— 多智能体深度研究、航天动态追踪、天文观测规划"
readme = "README.md"
requires-python = ">=3.14"
dependencies = [
    "langchain>=1.3",
    "langchain-deepseek>=1.1",
    "pydantic>=2.9",
    "pydantic-settings>=2.14",
    "typer>=0.12",
    "rich>=13.7",
    "tavily-python>=0.3",
    "httpx>=0.27",
    "trafilatura>=1.6",
]

[dependency-groups]
dev = [
    "pytest>=9.1.1",
]

[tool.pytest.ini_options]
pythonpath = ["."]
```

- [ ] **Step 2: 创建包结构与版本文件**

```bash
mkdir -p src/starforge/tools tests
```

`src/starforge/__init__.py`:
```python
__version__ = "0.1.0"
```

`.env.example`:
```
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
TAVILY_API_KEY=
MAX_QUERIES=5
LOG_LEVEL=INFO
```

- [ ] **Step 3: 追加 `.gitignore`**

在现有内容末尾追加：
```
.env
```

- [ ] **Step 4: 安装依赖并验证**

Run: `uv sync && uv run python -c "import starforge; print(starforge.__version__)"`
Expected: 输出 `0.1.0`，无报错

- [ ] **Step 5: 提交**

```bash
git add pyproject.toml src/starforge/__init__.py .env.example .gitignore uv.lock
git commit -m "chore: init starforge project skeleton"
```

---

## Task 2: 配置加载（config.py）

**Files:**
- Create: `src/starforge/config.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: 写失败测试**

`tests/conftest.py`:
```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
```

`tests/test_config.py`:
```python
import os
from starforge.config import Settings

def test_settings_from_env():
    os.environ["DEEPSEEK_API_KEY"] = "test-key"
    s = Settings(_env_file=None)
    assert s.deepseek_api_key == "test-key"
    assert s.max_queries == 5
    os.environ.pop("DEEPSEEK_API_KEY", None)
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL，`ModuleNotFoundError: starforge`

- [ ] **Step 3: 实现 `src/starforge/config.py`**

```python
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    tavily_api_key: str = ""
    max_queries: int = 5
    log_level: str = "INFO"


settings = Settings()
```

- [ ] **Step 4: 运行确认通过**

Run: `uv run pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/starforge/config.py tests/conftest.py tests/test_config.py
git commit -m "feat: add settings loader"
```

---

## Task 3: 结构化日志（logging.py）

**Files:**
- Create: `src/starforge/logging.py`

- [ ] **Step 1: 实现 `src/starforge/logging.py`**

```python
import logging
import sys


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )
```

- [ ] **Step 2: 验证运行**

Run: `uv run python -c "from starforge.logging import setup_logging; setup_logging(); import logging; logging.getLogger('starforge').info('hello')"`
Expected: 输出一行带时间戳的 `hello`

- [ ] **Step 3: 提交**

```bash
git add src/starforge/logging.py
git commit -m "feat: add structured logging"
```

---

## Task 4: 数据模型（report.py）

**Files:**
- Create: `src/starforge/report.py`
- Create: `tests/test_report.py`

- [ ] **Step 1: 写失败测试**

`tests/test_report.py`:
```python
from starforge.report import Note, ResearchPlan, Report, Section


def test_research_plan_from_dict():
    plan = ResearchPlan(topic="火星探测", queries=["q1", "q2"])
    assert len(plan.queries) == 2


def test_report_structure():
    sec = Section(heading="现状", content="正文", sources=["https://a"])
    report = Report(topic="t", summary="s", sections=[sec], sources=["https://a"])
    assert report.sections[0].heading == "现状"
    assert report.sources == ["https://a"]


def test_note_fields():
    note = Note(url="https://a", title="标题", summary="摘要")
    assert note.url == "https://a"
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_report.py -v`
Expected: FAIL，`ModuleNotFoundError: starforge.report`

- [ ] **Step 3: 实现 `src/starforge/report.py`**

```python
from pydantic import BaseModel


class Note(BaseModel):
    url: str
    title: str
    summary: str


class ResearchPlan(BaseModel):
    topic: str
    queries: list[str]


class Section(BaseModel):
    heading: str
    content: str
    sources: list[str] = []


class Report(BaseModel):
    topic: str
    summary: str
    sections: list[Section]
    sources: list[str] = []
```

- [ ] **Step 4: 运行确认通过**

Run: `uv run pytest tests/test_report.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/starforge/report.py tests/test_report.py
git commit -m "feat: add report data models"
```

---

## Task 5: 搜索工具（tools/search.py）

**Files:**
- Create: `src/starforge/tools/__init__.py`
- Create: `src/starforge/tools/search.py`
- Create: `tests/test_search.py`

- [ ] **Step 1: 写失败测试**

`tests/test_search.py`:
```python
from starforge.tools.search import SearchResult, StubProvider


def test_stub_provider_returns_fixed_results():
    stub = StubProvider(
        [SearchResult(url="https://a", title="A", content="内容A")]
    )
    results = stub.search("任意查询")
    assert len(results) == 1
    assert results[0].url == "https://a"


def test_tavily_parses_response(monkeypatch):
    from starforge.tools.search import TavilyProvider

    class FakeClient:
        def __init__(self, api_key):
            pass

        def search(self, query, max_results, search_depth):
            return {"results": [{"url": "https://x", "title": "T", "content": "C"}]}

    monkeypatch.setattr("starforge.tools.search.TavilyClient", FakeClient)
    p = TavilyProvider(api_key="k")
    results = p.search("q")
    assert results[0].title == "T"
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_search.py -v`
Expected: FAIL，`ModuleNotFoundError: starforge.tools.search`

- [ ] **Step 3: 实现 `src/starforge/tools/__init__.py` 与 `src/starforge/tools/search.py`**

`src/starforge/tools/__init__.py`:
```python
"""StarForge 工具层：搜索 / 抓取等取回原始资料的工具。"""
```

`src/starforge/tools/search.py`:
```python
from pydantic import BaseModel


class SearchResult(BaseModel):
    url: str
    title: str
    content: str


class SearchProvider:
    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        raise NotImplementedError


class TavilyProvider(SearchProvider):
    def __init__(self, api_key: str):
        from tavily import TavilyClient

        self._client = TavilyClient(api_key=api_key)

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        resp = self._client.search(
            query=query, max_results=max_results, search_depth="basic"
        )
        return [
            SearchResult(
                url=r["url"], title=r.get("title", ""), content=r.get("content", "")
            )
            for r in resp.get("results", [])
        ]


class StubProvider(SearchProvider):
    """测试用：返回固定结果，不联网。"""

    def __init__(self, results: list[SearchResult]):
        self._results = results

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        return self._results[:max_results]
```

- [ ] **Step 4: 运行确认通过**

Run: `uv run pytest tests/test_search.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/starforge/tools/ tests/test_search.py
git commit -m "feat: add search tool with stub and tavily providers"
```

---

## Task 6: 网页抓取（tools/fetch.py）

**Files:**
- Create: `src/starforge/tools/fetch.py`
- Create: `tests/test_fetch.py`

- [ ] **Step 1: 写失败测试**

`tests/test_fetch.py`:
```python
from starforge.tools.fetch import extract_text_from_html


def test_extract_text_from_html():
    html = "<html><body><article><h1>标题</h1><p>这是正文内容。</p></article></body></html>"
    text = extract_text_from_html(html)
    assert "标题" in text
    assert "正文内容" in text


def test_extract_raises_on_no_content():
    import pytest

    with pytest.raises(ValueError):
        extract_text_from_html("<html><body><script>var x=1;</script></body></html>")
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_fetch.py -v`
Expected: FAIL，`ModuleNotFoundError: starforge.tools.fetch`

- [ ] **Step 3: 实现 `src/starforge/tools/fetch.py`**

```python
import httpx
import trafilatura


def extract_text_from_html(html: str) -> str:
    text = trafilatura.extract(html)
    if not text:
        raise ValueError("无法从 HTML 中提取正文")
    return text.strip()


def fetch_text(url: str, timeout: float = 15.0) -> str:
    resp = httpx.get(
        url,
        timeout=timeout,
        headers={"User-Agent": "Mozilla/5.0 (StarForge research agent)"},
        follow_redirects=True,
    )
    resp.raise_for_status()
    return extract_text_from_html(resp.text)
```

- [ ] **Step 4: 运行确认通过**

Run: `uv run pytest tests/test_fetch.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/starforge/tools/fetch.py tests/test_fetch.py
git commit -m "feat: add webpage text extractor"
```

---

## Task 7: 核心研究循环（research.py）

**Files:**
- Create: `src/starforge/research.py`
- Create: `tests/test_research.py`

- [ ] **Step 1: 写失败测试**

`tests/test_research.py`:
```python
from types import SimpleNamespace

from starforge.report import Report
from starforge.research import run_research, _extract_json
from starforge.tools.search import SearchResult, StubProvider


def test_extract_json_plain():
    assert _extract_json('{"a": 1}') == '{"a": 1}'


def test_extract_json_code_fence():
    text = '```json\n{"a": 1}\n```'
    assert _extract_json(text) == '{"a": 1}'


def test_run_research_end_to_end_with_stubs(monkeypatch):
    stub_provider = StubProvider(
        [SearchResult(url="https://x", title="资料", content="内容")]
    )

    class StubLLM:
        def invoke(self, prompt):
            if "子问题" in prompt:
                return SimpleNamespace(
                    content='{"topic": "火星探测", "queries": ["火星探测最新任务"]}'
                )
            return SimpleNamespace(
                content='{"topic": "火星探测", "summary": "总览", '
                '"sections": [{"heading": "现状", "content": "正文", '
                '"sources": ["https://x"]}], "sources": ["https://x"]}'
            )

    def fake_fetch(url):
        return "火星探测相关资料正文"

    monkeypatch.setattr("starforge.research.fetch_text", fake_fetch)
    report = run_research(
        "火星探测", max_queries=1, provider=stub_provider, llm=StubLLM()
    )
    assert isinstance(report, Report)
    assert report.topic == "火星探测"
    assert len(report.sources) == 1
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_research.py -v`
Expected: FAIL，`ModuleNotFoundError: starforge.research`

- [ ] **Step 3: 实现 `src/starforge/research.py`**

```python
import json
import logging

from langchain_deepseek import ChatDeepSeek

from .config import settings
from .report import Note, Report, ResearchPlan, Section
from .tools.fetch import fetch_text
from .tools.search import SearchProvider, TavilyProvider

logger = logging.getLogger(__name__)


def _extract_json(text: str) -> str:
    """从 LLM 输出中提取 JSON：处理 ```json 代码块包裹。"""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    return text.strip()


def _build_llm() -> ChatDeepSeek:
    return ChatDeepSeek(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        temperature=0.3,
    )


def plan_research(llm, topic: str) -> ResearchPlan:
    prompt = (
        "你是太空研究规划师。请把研究主题拆分为 3-4 个具体、可搜索的子问题。\n"
        f"主题：{topic}\n"
        '只输出 JSON，格式：{"topic": "...", "queries": ["...", "..."]}'
    )
    resp = llm.invoke(prompt)
    data = json.loads(_extract_json(resp.content))
    return ResearchPlan(**data)


def _summarize(llm, title: str, url: str, content: str) -> str:
    prompt = (
        "请用 100 字以内总结下面资料的核心信息。\n"
        f"标题：{title}\n来源：{url}\n资料：{content[:3000]}"
    )
    return llm.invoke(prompt).content.strip()


def synthesize(llm, topic: str, plan: ResearchPlan, notes: list[Note]) -> Report:
    notes_txt = "\n\n".join(
        f"- [{n.title}]({n.url})\n{n.summary}" for n in notes
    )
    prompt = (
        "根据以下研究笔记，为主题生成结构化研究报告。\n"
        f"主题：{topic}\n"
        f"研究子问题：{', '.join(plan.queries)}\n"
        f"笔记：\n{notes_txt}\n"
        '输出 JSON：{"topic": "...", "summary": "150字总览", '
        '"sections": [{"heading": "...", "content": "正文", '
        '"sources": ["引用url"]}], "sources": ["所有引用url"]}'
    )
    resp = llm.invoke(prompt)
    data = json.loads(_extract_json(resp.content))
    return Report(**data)


def run_research(
    topic: str,
    max_queries: int | None = None,
    provider: SearchProvider | None = None,
    llm=None,
) -> Report:
    max_queries = max_queries or settings.max_queries
    provider = provider or TavilyProvider(settings.tavily_api_key)
    llm = llm or _build_llm()

    plan = plan_research(llm, topic)
    logger.info("研究计划：%s", " / ".join(plan.queries))

    notes: list[Note] = []
    for q in plan.queries[:max_queries]:
        logger.info("搜索：%s", q)
        results = provider.search(q)
        for r in results[:3]:
            try:
                content = fetch_text(r.url)
            except Exception as exc:
                logger.warning("抓取失败 %s：%s", r.url, exc)
                continue
            summary = _summarize(llm, r.title, r.url, content)
            notes.append(Note(url=r.url, title=r.title, summary=summary))

    return synthesize(llm, topic, plan, notes)
```

- [ ] **Step 4: 运行确认通过**

Run: `uv run pytest tests/test_research.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/starforge/research.py tests/test_research.py
git commit -m "feat: add core research loop"
```

---

## Task 8: CLI 入口（cli.py）

**Files:**
- Create: `src/starforge/cli.py`

- [ ] **Step 1: 实现 `src/starforge/cli.py`**

```python
import typer
from rich.console import Console

from .config import settings
from .logging import setup_logging
from .research import run_research

app = typer.Typer(help="StarForge：太空研究 Agent 平台")
console = Console()


@app.command()
def research(topic: str, max_queries: int = 5):
    """对一个太空主题进行深度研究，输出 Markdown 报告。"""
    setup_logging(settings.log_level)
    console.print(f"[bold blue]主题：[/bold blue]{topic}")
    report = run_research(topic, max_queries)

    console.print(f"\n[bold]## 总览[/bold]\n{report.summary}")
    for section in report.sections:
        console.print(f"\n[bold]## {section.heading}[/bold]\n{section.content}")
    console.print("\n[bold]## 来源[/bold]")
    for src in report.sources:
        console.print(f"- {src}")


if __name__ == "__main__":
    app()
```

- [ ] **Step 2: 验证 CLI 帮助**

Run: `uv run python -m starforge.cli --help`
Expected: 显示 `research` 子命令说明，无报错

- [ ] **Step 3: 提交**

```bash
git add src/starforge/cli.py
git commit -m "feat: add CLI entry"
```

---

## Task 9: 全量测试 + 冒烟（真实搜索一次）

**Files:** 无新增

- [ ] **Step 1: 跑全部单元测试**

Run: `uv run pytest -v`
Expected: 全部 PASS（test_config / test_report / test_search / test_fetch / test_research）

- [ ] **Step 2: 冒烟——真实跑一次（需先在 .env 填好 key）**

先确认 `.env` 存在且填了 `DEEPSEEK_API_KEY` 与 `TAVILY_API_KEY`：
```bash
uv run python -m starforge.cli research "火星探测 2026 年最新进展" --max-queries 2
```
Expected: 依次打印研究计划 → 搜索 → 最终 Markdown 报告（含来源列表）。若某次搜索/抓取失败会打印 `抓取失败` 警告但流程继续。

- [ ] **Step 3: 记录冒烟结果**

把一次真实输出存档到 `examples/mars-2026.md`（新建 `examples/` 目录），后续阶段和简历可引用。

- [ ] **Step 4: 提交**

```bash
git add examples/mars-2026.md
git commit -m "docs: add smoke test report example"
```

---

## 完成标准（阶段 0+1）

1. `uv run pytest` 全绿
2. `uv run python -m starforge.cli research "某个太空主题"` 能输出真实 Markdown 报告
3. 报告含：总览、分节正文、来源列表
4. 用户能向别人解释：研究循环的"计划 → 搜索 → 抓取 → 总结 → 合成"每一步在做什么
