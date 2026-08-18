from pydantic import BaseModel


#研究笔记（来源链接，网页标题，提炼要点）
class Note(BaseModel):
    url: str      
    title: str
    summary: str


#研究计划（研究主题，拆开的子问题列表）
class ResearchPlan(BaseModel):
    topic: str
    queries: list[str]


#报告的一个章节（章节标题，章节正文，章节引用的链接）
class Section(BaseModel):
    heading: str
    content: str
    sources: list[str] = []


#最终报告（主题，总览，章节列表，全部来源汇总）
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
