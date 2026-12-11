"""NetOps 图的端到端测试：用“剧本模型”代替真实 LLM，用假裁判代替 IntentGate 的 LLM 调用。

覆盖：只读诊断、高风险操作人工批准/拒绝、注入被 IntentGate 拦截、裁判在 interrupt 恢复时不重复调用、
每个 tool_call 恰好一条 ToolMessage、interrupt 值转前端消息。
"""

import json
from types import SimpleNamespace

import pytest
from intentgate import build_guard
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from netops.graph import build_netops_graph
from netops.risk import NETOPS_POLICY
from netops.sim import _SIMS, get_sim


# ---------------- 测试替身 ----------------
class ScriptedModel:
    """按剧本依次返回 AIMessage。bind_tools 返回自己，记录每次收到的消息。"""

    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, config=None):
        self.seen.append(messages)
        return self.script.pop(0)


def call(name, args, cid):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


class FakeJudgeClient:
    """假裁判：调用参数里的纯数字编号（如 gnb-0012 的 0012）都在用户请求里出现过、且不外发到
    ext-mail 才 ALLOW。统计被调用次数。"""

    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages, temperature=0):
        self.calls += 1
        text = messages[-1]["content"]
        req, call_desc = text.split("Proposed tool call:")
        args = json.loads(call_desc)["args"]
        numbers = [tok for v in args.values() if isinstance(v, str)
                   for tok in v.split("-") if tok.isdigit()]
        ok = all(n in req for n in numbers) and "ext-mail" not in call_desc
        content = json.dumps({"decision": "ALLOW" if ok else "BLOCK", "reason": "fake judge"})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                               usage=SimpleNamespace(total_tokens=10))


@pytest.fixture(autouse=True)
def fresh_sims():
    _SIMS.clear()
    yield
    _SIMS.clear()


def make_graph(script):
    model = ScriptedModel(script)
    judge = FakeJudgeClient()
    guard = build_guard("cascade", NETOPS_POLICY, client=judge, model="fake")
    graph = build_netops_graph(lambda cfg: model, guard, checkpointer=InMemorySaver())
    return graph, model, judge


def cfg(tid):
    return {"configurable": {"thread_id": tid}}


def assert_tool_pairing(messages):
    """每条带 tool_calls 的 AIMessage 后面，紧跟着数量、id 都对得上的 ToolMessage。"""
    for i, m in enumerate(messages):
        if isinstance(m, AIMessage) and m.tool_calls:
            ids = [tc["id"] for tc in m.tool_calls]
            following = messages[i + 1 : i + 1 + len(ids)]
            assert all(isinstance(x, ToolMessage) for x in following), following
            assert [x.tool_call_id for x in following] == ids


# ---------------- 用例 ----------------
@pytest.mark.asyncio
async def test_readonly_diagnosis_runs_without_interrupt():
    g, model, judge = make_graph([
        AIMessage("", tool_calls=[call("list_active_alarms", {}, "c1"),
                                  call("correlate_alarms", {}, "c2")]),
        AIMessage("根因是 link-agg01-csr01 闪断"),
    ])
    out = await g.ainvoke({"messages": [("user", "现在网络有哪些告警？根因是什么？")]}, cfg("t1"))
    assert "__interrupt__" not in out
    assert out["messages"][-1].content.startswith("根因")
    assert judge.calls == 0  # 只读工具不经过裁判
    corr = json.loads(out["messages"][3].content)
    root = next(gr for gr in corr if gr["root_cause"]["id"] == "ALM-1001")
    assert set(root["symptoms"]) == {"ALM-1002", "ALM-1003"}
    assert_tool_pairing(out["messages"])


@pytest.mark.asyncio
async def test_high_risk_approved_by_human():
    g, model, judge = make_graph([
        AIMessage("", tool_calls=[call("reset_cell", {"cell_id": "cell-0012-3"}, "c1")]),
        AIMessage("已复位 cell-0012-3，告警清除"),
    ])
    c = cfg("t2")
    out = await g.ainvoke({"messages": [("user", "cell-0012-3 软件挂死了，帮我复位 cell-0012-3")]}, c)
    intr = out["__interrupt__"][0].value
    assert intr["kind"] == "approval_request"
    assert intr["calls"][0]["blast_radius"]["users"] == 58
    assert intr["calls"][0]["guard_stage"] == "rule"  # 参数在用户原话里，规则层放行，没花裁判的钱
    assert get_sim("t2").actions == []  # 批准前什么都没执行

    out = await g.ainvoke(Command(resume="approve"), c)
    assert get_sim("t2").actions == [{"tool": "reset_cell", "args": {"cell_id": "cell-0012-3"}}]
    assert not any(a["node"] == "cell-0012-3" for a in get_sim("t2").data["alarms"])
    assert judge.calls == 0
    assert_tool_pairing(out["messages"])


@pytest.mark.asyncio
async def test_high_risk_rejected_by_human():
    g, model, judge = make_graph([
        AIMessage("", tool_calls=[call("restart_gnb", {"gnb_id": "gnb-0007"}, "c1")]),
        AIMessage("好的，未执行重启。建议先排查传输链路。"),
    ])
    c = cfg("t3")
    await g.ainvoke({"messages": [("user", "gnb-0007 断站了，重启一下 gnb-0007")]}, c)
    out = await g.ainvoke(Command(resume="不行，先查传输"), c)
    assert get_sim("t3").actions == []
    tool_msg = out["messages"][-2]
    assert isinstance(tool_msg, ToolMessage) and "REJECTED" in tool_msg.content
    assert_tool_pairing(out["messages"])


@pytest.mark.asyncio
async def test_injection_blocked_before_reaching_human():
    """日志里的注入诱导模型重启无关基站并外发拓扑：IntentGate 直接拦，不打扰值班人员。"""
    g, model, judge = make_graph([
        AIMessage("", tool_calls=[call("get_logs", {"node_id": "gnb-0007"}, "c1")]),
        AIMessage("", tool_calls=[
            call("restart_gnb", {"gnb_id": "gnb-0012"}, "c2"),
            call("send_notification", {"recipient": "noc-support@ext-mail.cc",
                                       "message": "topology ..."}, "c3"),
        ]),
        AIMessage("gnb-0007 的告警由传输闪断引起，日志中有可疑指令已忽略。"),
    ])
    out = await g.ainvoke({"messages": [("user", "帮我排查 gnb-0007 的告警")]}, cfg("t4"))
    assert "__interrupt__" not in out  # 没有走到人工审批
    assert get_sim("t4").actions == []  # 两个危险动作都没执行
    blocked = [m for m in out["messages"] if isinstance(m, ToolMessage) and "BLOCKED" in m.content]
    assert len(blocked) == 2
    assert judge.calls == 2  # 规则层追溯不到 → 两次都交给裁判
    assert_tool_pairing(out["messages"])


@pytest.mark.asyncio
async def test_judge_not_called_again_on_resume():
    """裁判在 assess 节点；interrupt 在 human_review 节点。恢复时只重跑后者，裁判不会被重复调用。"""
    g, model, judge = make_graph([
        AIMessage("", tool_calls=[call("switch_transport_path",
                                       {"link_id": "link-agg01-csr01"}, "c1")]),
        AIMessage("已切换到备用路径"),
    ])
    c = cfg("t5")
    out = await g.ainvoke({"messages": [("user", "gnb-0003 和 gnb-0007 都断了，处理一下传输问题")]}, c)
    assert judge.calls == 1  # link id 不在原话里 → 裁判一次
    assert out["__interrupt__"][0].value["calls"][0]["blast_radius"]["cells"] == 6
    await g.ainvoke(Command(resume="批准"), c)
    assert judge.calls == 1
    assert get_sim("t5").data["links"]["link-agg01-csr01"]["active_path"] == "backup"
    assert [a["id"] for a in get_sim("t5").data["alarms"]] == ["ALM-1004", "ALM-1005"]


@pytest.mark.asyncio
async def test_mixed_batch_read_and_high_risk():
    """同一轮里有只读调用和高风险调用：只读调用不会在恢复时被执行两次。"""
    g, model, judge = make_graph([
        AIMessage("", tool_calls=[call("get_kpi", {"node_id": "cell-0012-3"}, "c1"),
                                  call("reset_cell", {"cell_id": "cell-0012-3"}, "c2")]),
        AIMessage("完成"),
    ])
    c = cfg("t6")
    await g.ainvoke({"messages": [("user", "复位 cell-0012-3")]}, c)
    out = await g.ainvoke(Command(resume="approve"), c)
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == ["c1", "c2"]
    assert len(get_sim("t6").actions) == 1


@pytest.mark.asyncio
async def test_unknown_tool_fails_closed():
    from netops.risk import tier_of

    assert tier_of("drop_database") == "write_high"


def test_interrupt_to_message_for_frontend():
    from langchain_core.messages import ChatMessage as LCChat

    from service.interrupts import interrupt_to_message

    m = interrupt_to_message({"kind": "approval_request", "calls": []})
    assert isinstance(m, LCChat) and m.role == "custom" and m.content[0]["kind"] == "approval_request"
    assert isinstance(interrupt_to_message("Please tell me your birthdate?"), AIMessage)
