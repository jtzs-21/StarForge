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

    def to_markdown(self) -> str:
        """把结构化报告渲染成 Markdown 文本。"""
        lines = [f"# {self.topic}", "", self.summary]
        for section in self.sections:
            lines += ["", f"## {section.heading}", "", section.content]
        lines += ["", "## 来源"]
        lines += [f"- {u}" for u in self.sources]
        return "\n".join(lines)
