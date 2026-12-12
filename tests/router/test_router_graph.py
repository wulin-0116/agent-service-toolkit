"""auto 路由图的集成测试：真实的 netops 图 + 剧本模型 + 假裁判，research / chatbot 用最小替身。"""

import json
from types import SimpleNamespace

import pytest
from intentgate import build_guard
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import entrypoint
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.types import Command

from netops.graph import build_netops_graph
from netops.risk import NETOPS_POLICY
from netops.sim import _SIMS, get_sim
from router.classifier import CLARIFY_REPLY
from router.graph import HIDDEN_NODES, build_router_graph, deferred_question


def call(name, args, cid):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


class ScriptedModel:
    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, config=None):
        self.seen.append(messages)
        return self.script.pop(0)


class RouterModel:
    def __init__(self, *agents):
        self.agents = list(agents)
        self.calls = 0

    async def ainvoke(self, messages, config=None):
        self.calls += 1
        return AIMessage(json.dumps({"agent": self.agents.pop(0), "reason": "test"}))


class FakeJudge:
    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        content = json.dumps({"decision": "ALLOW", "reason": "fake"})
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(total_tokens=1),
        )


def make_research(answer="北京明天晴"):
    seen = []
    counter = iter(range(1000))

    async def node(state):
        seen.append(list(state["messages"]))
        n = next(counter)
        return {
            "messages": [
                AIMessage("", tool_calls=[call("WebSearch", {"query": "q"}, f"r{n}")]),
                ToolMessage("搜索结果", tool_call_id=f"r{n}"),
                AIMessage(answer),
            ]
        }

    g = StateGraph(MessagesState)
    g.add_node("m", node)
    g.set_entry_point("m")
    g.add_edge("m", END)
    return g.compile(), seen


def make_chatbot(answer="我是通用助手"):
    seen = []

    @entrypoint()
    async def chatbot(inputs, *, previous, config):
        seen.append(list(inputs["messages"]))
        return entrypoint.final(value={"messages": [AIMessage(answer)]}, save=None)

    return chatbot, seen


@pytest.fixture(autouse=True)
def fresh_sims():
    _SIMS.clear()
    yield
    _SIMS.clear()


def setup(netops_script=(), router_answers=()):
    netops_model = ScriptedModel(netops_script)
    judge = FakeJudge()
    netops = build_netops_graph(
        lambda cfg: netops_model, build_guard("cascade", NETOPS_POLICY, client=judge, model="f")
    )
    research, research_seen = make_research()
    chatbot, chatbot_seen = make_chatbot()
    router_model = RouterModel(*router_answers)
    graph = build_router_graph(
        {"netops": netops, "research": research, "chatbot": chatbot},
        lambda: router_model,
        checkpointer=InMemorySaver(),
    )
    return SimpleNamespace(
        graph=graph,
        netops_model=netops_model,
        judge=judge,
        research_seen=research_seen,
        chatbot_seen=chatbot_seen,
        router_model=router_model,
    )


def cfg(tid="t"):
    return {"configurable": {"thread_id": tid}}


async def send(graph, text, config):
    """照抄 service._handle_input：有挂起的 interrupt 就当作 resume。"""
    state = await graph.aget_state(config)
    pending = any(getattr(t, "interrupts", None) for t in state.tasks)
    inp = Command(resume=text) if pending else {"messages": [HumanMessage(text)]}
    return await graph.ainvoke(inp, config)


async def pending_interrupts(graph, config):
    state = await graph.aget_state(config)
    return [i for t in state.tasks for i in (getattr(t, "interrupts", None) or [])]


def tool_names(messages):
    return [c["name"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]


# ---------------- 基本分派 ----------------
@pytest.mark.asyncio
async def test_mention_routes_without_model_and_strips_prefix():
    s = setup()
    out = await send(s.graph, "@research 北京明天天气", cfg())
    assert s.router_model.calls == 0
    assert len(s.research_seen) == 1
    assert s.research_seen[0][-1].content == "北京明天天气"
    assert out["messages"][0].content == "@research 北京明天天气"  # 主历史保留原话
    assert out["messages"][-1].content == "北京明天晴"
    assert out["route_log"][0]["source"] == "rule"


@pytest.mark.asyncio
async def test_clarify_replies_without_dispatch():
    s = setup(router_answers=["clarify"])
    out = await send(s.graph, "帮我查一下", cfg())
    assert out["messages"][-1].content == CLARIFY_REPLY
    assert s.research_seen == [] and s.chatbot_seen == []


@pytest.mark.asyncio
async def test_entrypoint_child_reply_is_kept_and_owned():
    s = setup(router_answers=["chatbot"])
    out = await send(s.graph, "讲个笑话", cfg())
    reply = out["messages"][-1]
    assert reply.content == "我是通用助手"
    assert out["owners"][reply.id] == "chatbot"


# ---------------- 两层上下文 ----------------
@pytest.mark.asyncio
async def test_each_agent_sees_only_its_own_tool_calls():
    s = setup(
        netops_script=[
            AIMessage("", tool_calls=[call("list_active_alarms", {}, "n1")]),
            AIMessage("当前 5 条告警，根因是 link-agg01-csr01 闪断"),
            AIMessage("约 1038 名用户受影响"),
        ],
        router_answers=["netops"],
    )
    c = cfg()
    await send(s.graph, "gnb-0003 为什么掉线了", c)
    await send(s.graph, "@research 顺便查下北京天气", c)
    out = await send(s.graph, "那影响多少用户", c)

    assert "list_active_alarms" not in tool_names(s.research_seen[0])
    netops_followup = s.netops_model.seen[-1]
    assert tool_names(netops_followup) == ["list_active_alarms"]  # 自己的查询记录还在
    assert "WebSearch" not in tool_names(netops_followup)  # 看不到 research 的
    assert out["messages"][-1].content == "约 1038 名用户受影响"
    assert [e["agent"] for e in out["route_log"] if "source" in e] == [
        "netops",
        "research",
        "netops",
    ]


# ---------------- 审批穿透 ----------------
SWITCH = [
    AIMessage("", tool_calls=[call("switch_transport_path", {"link_id": "link-agg01-csr01"}, "c1")])
]


@pytest.mark.asyncio
async def test_approval_interrupt_passes_through_and_resumes_once():
    s = setup(netops_script=[*SWITCH, AIMessage("已切换到备用路径")])
    c = cfg()
    await send(s.graph, "把 link-agg01-csr01 切换到备用路径", c)
    interrupts = await pending_interrupts(s.graph, c)
    assert len(interrupts) == 1 and interrupts[0].value["kind"] == "approval_request"
    assert get_sim("t").actions == []
    judge_calls = s.judge.calls

    out = await send(s.graph, "批准", c)
    assert [a["tool"] for a in get_sim("t").actions] == ["switch_transport_path"]
    assert s.judge.calls == judge_calls  # 恢复时裁判不重跑
    assert out["messages"][-1].content == "已切换到备用路径"
    assert await pending_interrupts(s.graph, c) == []


@pytest.mark.asyncio
async def test_new_question_while_approval_pending_is_rerouted():
    s = setup(
        netops_script=[*SWITCH, AIMessage("操作已取消，未做任何变更。")],
        router_answers=["research"],
    )
    c = cfg()
    await send(s.graph, "把 link-agg01-csr01 切换到备用路径", c)
    out = await send(s.graph, "北京明天天气怎么样", c)

    assert get_sim("t").actions == []
    assert len(s.research_seen) == 1
    assert s.research_seen[0][-1].content == "北京明天天气怎么样"
    assert await pending_interrupts(s.graph, c) == []
    tail = out["messages"][-5:]
    assert isinstance(tail[0], AIMessage) and "取消" in tail[0].content
    assert isinstance(tail[1], HumanMessage) and tail[1].content == "北京明天天气怎么样"
    assert tool_names(tail[2:]) == ["WebSearch"]
    assert tail[4].content == "北京明天晴"
    assert [e["agent"] for e in out["route_log"] if "source" in e] == ["netops", "research"]


@pytest.mark.asyncio
async def test_explicit_reject_is_not_rerouted():
    s = setup(netops_script=[*SWITCH, AIMessage("好的，已取消。")])
    c = cfg()
    await send(s.graph, "把 link-agg01-csr01 切换到备用路径", c)
    out = await send(s.graph, "拒绝", c)
    assert get_sim("t").actions == []
    assert s.research_seen == [] and s.chatbot_seen == []
    assert out["messages"][-1].content == "好的，已取消。"
    assert not out.get("deferred")


# ---------------- 小函数 ----------------
@pytest.mark.parametrize(
    "answer,expected",
    [("北京天气", "北京天气"), ("拒绝", None), ("approve", None), ("  ", None)],
)
def test_deferred_question(answer, expected):
    out = {"reviews": [{"status": "rejected_by_human", "human_answer": answer}]}
    assert deferred_question(out) == expected


def test_deferred_question_ignores_approved_reviews():
    assert deferred_question({"reviews": [{"status": "approved", "human_answer": "随便"}]}) is None


def test_missing_agent_raises():
    with pytest.raises(ValueError):
        build_router_graph({"netops": object()}, lambda: None)


def test_graph_declares_hidden_stream_nodes():
    s = setup()
    assert s.graph.stream_hidden_nodes == HIDDEN_NODES
