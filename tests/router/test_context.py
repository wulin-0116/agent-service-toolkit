"""子 Agent 上下文视图的单元测试。"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from router.context import build_context, complete_tool_segments, new_messages


def tc(name, i):
    return {"name": name, "args": {}, "id": i, "type": "tool_call"}


def conversation():
    """netops 查了告警 → research 查了天气 → 用户追问告警。"""
    msgs = [
        HumanMessage("现在网络有什么告警", id="h1"),
        AIMessage("", tool_calls=[tc("list_active_alarms", "n1")], id="a1"),
        ToolMessage('[{"id": "ALM-1001"}]', tool_call_id="n1", id="t1"),
        AIMessage("有 5 条告警，根因是 link-agg01-csr01 闪断", id="a2"),
        HumanMessage("顺便查下北京天气", id="h2"),
        AIMessage("", tool_calls=[tc("WebSearch", "r1")], id="a3"),
        ToolMessage("晴 3°C", tool_call_id="r1", id="t2"),
        AIMessage("北京明天晴", id="a4"),
    ]
    owners = {
        "a1": "netops",
        "t1": "netops",
        "a2": "netops",
        "a3": "research",
        "t2": "research",
        "a4": "research",
    }
    return msgs, owners


def ids(msgs):
    return [m.id for m in msgs]


def test_full_keeps_everything():
    msgs, owners = conversation()
    assert ids(build_context(msgs, "netops", owners, "full")) == ids(msgs)


def test_shared_drops_all_tool_segments():
    msgs, owners = conversation()
    assert ids(build_context(msgs, "netops", owners, "shared")) == ["h1", "a2", "h2", "a4"]


def test_two_layer_keeps_only_own_tools():
    msgs, owners = conversation()
    assert ids(build_context(msgs, "netops", owners, "two_layer")) == [
        "h1",
        "a1",
        "t1",
        "a2",
        "h2",
        "a4",
    ]
    research_view = build_context(msgs, "research", owners, "two_layer")
    assert ids(research_view) == ["h1", "a2", "h2", "a3", "t2", "a4"]
    # research 看不到 netops 的任何工具调用
    names = [c["name"] for m in research_view if isinstance(m, AIMessage) for c in m.tool_calls]
    assert names == ["WebSearch"]


def test_chatbot_sees_no_tool_calls():
    msgs, owners = conversation()
    view = build_context(msgs, "chatbot", owners, "two_layer")
    assert not any(isinstance(m, ToolMessage) for m in view)


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        build_context([], "netops", {}, "everything")


# ---------------- 工具段完整性 ----------------
def test_incomplete_tool_call_is_dropped():
    msgs = [
        HumanMessage("q", id="h"),
        AIMessage("", tool_calls=[tc("a", "c1"), tc("b", "c2")], id="x"),
        ToolMessage("only one", tool_call_id="c1", id="t"),
        AIMessage("final", id="f"),
    ]
    assert ids(complete_tool_segments(msgs)) == ["h", "f"]


def test_orphan_tool_message_is_dropped():
    msgs = [HumanMessage("q", id="h"), ToolMessage("orphan", tool_call_id="zz", id="t")]
    assert ids(complete_tool_segments(msgs)) == ["h"]


def test_complete_segment_with_multiple_calls_kept():
    msgs = [
        AIMessage("", tool_calls=[tc("a", "c1"), tc("b", "c2")], id="x"),
        ToolMessage("1", tool_call_id="c1", id="t1"),
        ToolMessage("2", tool_call_id="c2", id="t2"),
    ]
    assert ids(complete_tool_segments(msgs)) == ["x", "t1", "t2"]


# ---------------- 取新消息 ----------------
def test_new_messages_from_stategraph_style_output():
    sent = [HumanMessage("q", id="h")]
    out = {
        "messages": [
            *sent,
            AIMessage("", tool_calls=[tc("a", "c")], id="x"),
            ToolMessage("r", tool_call_id="c", id="t"),
            AIMessage("ans", id="f"),
        ]
    }
    assert ids(new_messages(sent, out)) == ["x", "t", "f"]


def test_new_messages_from_entrypoint_style_output():
    """chatbot 是 @entrypoint，只返回本轮回答；按长度切片会得到空列表。"""
    sent = [HumanMessage("q1", id="h1"), AIMessage("a1", id="a1"), HumanMessage("q2", id="h2")]
    out = {"messages": [AIMessage("a2", id="a2")]}
    assert ids(new_messages(sent, out)) == ["a2"]
    assert out["messages"][len(sent) :] == []  # 反例：切片取不到
