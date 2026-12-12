"""服务层 /stream 对 auto 路由图的输出：路由标签、去重（消息和审批卡片各只推一次）、审批挂起时发新问题。"""

import json
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from test_router_graph import SWITCH, fresh_sims, setup  # noqa: F401

from schema import ChatMessage, StreamInput


async def stream(graph, text, thread="s"):
    with patch("service.service.get_agent", return_value=graph):
        from service.service import message_generator

        out = []
        async for chunk in message_generator(
            StreamInput(message=text, thread_id=thread, stream_tokens=False), agent_id="auto"
        ):
            if chunk.strip() == "data: [DONE]":
                continue
            payload = json.loads(chunk.removeprefix("data: "))
            assert payload["type"] == "message", payload
            out.append(ChatMessage.model_validate(payload["content"]))
        return out


def kinds(messages):
    return [m.custom_data.get("kind") for m in messages if m.type == "custom"]


@pytest.mark.asyncio
async def test_route_label_then_answer_once():
    s = setup(router_answers=["chatbot"])
    msgs = await stream(s.graph, "讲个笑话")
    assert kinds(msgs) == ["route"]
    assert msgs[0].custom_data["agent"] == "chatbot"
    assert [m.content for m in msgs if m.type == "ai"] == ["我是通用助手"]


@pytest.mark.asyncio
async def test_research_tool_messages_not_duplicated():
    s = setup()
    msgs = await stream(s.graph, "@research 北京天气")
    assert [m.type for m in msgs] == ["custom", "ai", "tool", "ai"]


@pytest.mark.asyncio
async def test_single_approval_card_and_resume():
    s = setup(netops_script=[*SWITCH, AIMessage("已切换到备用路径")])
    first = await stream(s.graph, "把 link-agg01-csr01 切换到备用路径")
    assert kinds(first) == ["route", "approval_request"]
    assert sum(1 for m in first if m.type == "ai" and m.tool_calls) == 1

    second = await stream(s.graph, "approve")
    assert kinds(second) == []
    assert [m.type for m in second] == ["tool", "ai"]
    assert second[-1].content == "已切换到备用路径"


@pytest.mark.asyncio
async def test_new_question_while_pending_streams_cancel_then_new_answer():
    s = setup(
        netops_script=[*SWITCH, AIMessage("操作已取消，未做任何变更。")],
        router_answers=["research"],
    )
    await stream(s.graph, "把 link-agg01-csr01 切换到备用路径")
    msgs = await stream(s.graph, "北京明天天气怎么样")
    ai_text = [m.content for m in msgs if m.type == "ai" and m.content]
    assert ai_text == ["操作已取消，未做任何变更。", "北京明天晴"]
    assert kinds(msgs) == ["route"]
    assert msgs[[m.type for m in msgs].index("custom")].custom_data["agent"] == "research"
    assert not any(m.type == "human" for m in msgs)
