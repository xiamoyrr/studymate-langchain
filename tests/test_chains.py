import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from studymate.chains import (
    build_plan_chain,
    demo_plan,
    parse_plan,
    plan_to_markdown,
)

PLAN_JSON = json.dumps(
    {
        "title": "LangChain 七天入门",
        "goal": "能够独立完成一个 RAG 小项目",
        "days": [
            {
                "day": 1,
                "focus": "理解 LCEL",
                "tasks": ["阅读文档", "跑通最小链"],
                "deliverable": "一个可运行的 prompt | llm 示例",
            }
        ],
        "tips": ["每天写笔记"],
    },
    ensure_ascii=False,
)


def test_plan_chain_and_parser():
    llm = FakeListChatModel(responses=[PLAN_JSON])
    chain = build_plan_chain(llm)
    raw = chain.invoke(
        {
            "topic": "LangChain",
            "days": 7,
            "hours": 2,
            "level": "熟悉 Python",
        }
    )
    plan = parse_plan(raw)
    assert plan.title == "LangChain 七天入门"
    assert plan.days[0].day == 1
    assert plan.days[0].tasks


def test_demo_plan_has_requested_number_of_days():
    plan = demo_plan("RAG", days=5, hours=2, level="零基础")
    assert len(plan.days) == 5
    assert plan.days[-1].day == 5
    assert plan.tips


def test_plan_markdown_contains_title_and_deliverable():
    plan = demo_plan("LangChain", days=3, hours=1.5, level="有一些编程基础")
    markdown = plan_to_markdown(plan)
    assert plan.title in markdown
    assert "产出" in markdown
