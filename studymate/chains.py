"""Structured-output study-plan chain."""

from __future__ import annotations

from pydantic import BaseModel, Field

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

PLAN_SYSTEM_PROMPT = """你是一名经验丰富的学习规划师。
请根据用户给出的主题、天数、每天可用时间和当前基础，制定可执行的学习计划。
要求：
1. 每天的任务具体、可验证，避免“多练习”这类空话；
2. 任务量要与每天可用时间匹配；
3. 每天给出一个明确的产出物；
4. 只输出 JSON，不要输出 Markdown 代码块或额外解释。
{format_instructions}"""


class StudyDay(BaseModel):
    day: int = Field(description="第几天，从 1 开始")
    focus: str = Field(description="当天的学习重点")
    tasks: list[str] = Field(description="3-5 个具体任务")
    deliverable: str = Field(description="当天结束时可以检查的产出物")


class StudyPlan(BaseModel):
    title: str = Field(description="计划标题")
    goal: str = Field(description="计划结束时应达到的目标")
    days: list[StudyDay] = Field(description="逐日安排")
    tips: list[str] = Field(default_factory=list, description="执行建议")


def build_plan_parser() -> PydanticOutputParser:
    return PydanticOutputParser(pydantic_object=StudyPlan)


def build_plan_chain(llm: BaseChatModel):
    parser = build_plan_parser()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", PLAN_SYSTEM_PROMPT),
            (
                "human",
                "学习主题：{topic}\n"
                "计划天数：{days} 天\n"
                "每天可用时间：{hours} 小时\n"
                "当前基础：{level}\n"
                "请生成逐日学习计划。",
            ),
        ]
    ).partial(format_instructions=parser.get_format_instructions())
    return prompt | llm | StrOutputParser()


def parse_plan(text: str) -> StudyPlan:
    return build_plan_parser().parse(text)


def demo_plan(topic: str, days: int, hours: float, level: str) -> StudyPlan:
    """A deterministic plan used by the offline demo mode."""

    focuses = [
        "建立全局认识",
        "掌握核心概念",
        "完成最小示例",
        "拆解关键机制",
        "做一个综合练习",
        "复盘与查漏补缺",
        "完成小项目",
        "整理笔记与输出",
    ]
    plan_days: list[StudyDay] = []
    for index in range(1, days + 1):
        focus = focuses[(index - 1) % len(focuses)]
        plan_days.append(
            StudyDay(
                day=index,
                focus=f"{focus}：{topic}",
                tasks=[
                    f"用 {max(1, round(hours * 0.4, 1))} 小时阅读/观看 {topic} 的相关材料",
                    f"用 {max(1, round(hours * 0.4, 1))} 小时动手写下 3 个要点并跑通一个示例",
                    f"用 {max(1, round(hours * 0.2, 1))} 小时做 5 分钟自测，记录仍然模糊的问题",
                ],
                deliverable="一页学习笔记 + 一个可运行的示例/练习记录",
            )
        )

    return StudyPlan(
        title=f"{topic} · {days} 天学习计划（演示）",
        goal=f"在 {days} 天内从“{level}”达到能够独立完成一个 {topic} 小项目的水平。",
        days=plan_days,
        tips=[
            "演示模式使用固定模板生成计划，配置真实模型后可获得个性化内容。",
            "每天结束前用 5 分钟写下“今天学会了什么、还卡在哪里”。",
            "每 2-3 天安排一次主动回忆，避免只看不练。",
        ],
    )


def plan_to_markdown(plan: StudyPlan) -> str:
    lines = [f"### {plan.title}", "", f"**目标**：{plan.goal}", ""]
    for day in plan.days:
        lines.append(f"**第 {day.day} 天 · {day.focus}**")
        lines.extend(f"- {task}" for task in day.tasks)
        lines.append(f"- 产出：{day.deliverable}")
        lines.append("")
    if plan.tips:
        lines.append("**执行建议**")
        lines.extend(f"- {tip}" for tip in plan.tips)
    return "\n".join(lines)
