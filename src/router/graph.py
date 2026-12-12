"""auto 路由图：route → dispatch → END，外加审批挂起时的 add_deferred 回环。

route         级联分类；clarify 直接回一句反问并结束
dispatch      按两层上下文调用子 Agent，记录每条新消息属于谁；子图的 interrupt 原样穿透
add_deferred  审批挂起时用户发来的不是批准/拒绝，而是新问题：审批已按拒绝结束，
              这里把那句话补成新的用户消息，再路由一次
"""

from __future__ import annotations

import operator
import time
from collections.abc import Callable, Mapping
from typing import Annotated, Any, Literal
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ChatMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, MessagesState, StateGraph

from netops.graph import APPROVE_WORDS
from router.cards import AGENT_CARDS, CLARIFY
from router.classifier import CLARIFY_REPLY, _text, classify
from router.context import ContextMode, build_context, new_messages

REJECT_WORDS = ("reject", "rejected", "no", "n", "拒绝", "取消", "不同意", "不要", "否")
HIDDEN_NODES = frozenset({"dispatch", "add_deferred"})


def _merge(a: dict[str, str] | None, b: dict[str, str] | None) -> dict[str, str]:
    return {**(a or {}), **(b or {})}


class RouterState(MessagesState, total=False):
    owners: Annotated[dict[str, str], _merge]
    route: str
    route_text: str
    route_log: Annotated[list[dict[str, Any]], operator.add]
    deferred: str | None


def is_decision(answer: str) -> bool:
    a = answer.strip().lower()
    return a in APPROVE_WORDS or a in REJECT_WORDS


def deferred_question(output: Mapping) -> str | None:
    """审批被一句“非批准/拒绝”的话结束时，返回那句话。"""
    for r in output.get("reviews") or []:
        answer = str(r.get("human_answer", ""))
        if r.get("status") == "rejected_by_human" and answer.strip() and not is_decision(answer):
            return answer.strip()
    return None


def _last_human(messages: list[BaseMessage]) -> HumanMessage | None:
    return next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)


def build_router_graph(
    agents: Mapping[str, Any],
    get_router_model: Callable[[], BaseChatModel | None],
    context_mode: ContextMode = "two_layer",
    checkpointer: Any = None,
):
    missing = set(AGENT_CARDS) - set(agents)
    if missing:
        raise ValueError(f"router graph is missing agents: {sorted(missing)}")

    async def route(state: RouterState) -> dict:
        messages = state["messages"]
        last = _last_human(messages)
        text = _text(last) if last else ""
        history = messages[: messages.index(last)] if last else []
        decision = await classify(text, get_router_model(), history, state.get("route"))
        log = {"turn": sum(isinstance(m, HumanMessage) for m in messages), **decision.to_log()}
        update: dict[str, Any] = {
            "route": decision.agent,
            "route_text": decision.message,
            "route_log": [log],
            "deferred": None,
        }
        card = AGENT_CARDS.get(decision.agent)
        # 与 agents.utils.CustomData 同格式；不 import 它，因为 agents 包会反过来 import auto_agent
        get_stream_writer()(
            ChatMessage(
                role="custom",
                content=[
                    {
                        "kind": "route",
                        "agent": decision.agent,
                        "title": card.title if card else "需要澄清",
                        "source": decision.source,
                        "reason": decision.reason,
                    }
                ],
            )
        )
        if decision.agent == CLARIFY:
            update["messages"] = [AIMessage(CLARIFY_REPLY, id=str(uuid4()))]
        return update

    async def dispatch(state: RouterState, config: RunnableConfig) -> dict:
        agent = state["route"]
        sent = build_context(state["messages"], agent, state.get("owners"), context_mode)
        last = _last_human(sent)
        if last is not None and state.get("route_text") and state["route_text"] != _text(last):
            # @ 指定的前缀只给路由看，子 Agent 收到的是去掉前缀的原话
            sent[sent.index(last)] = HumanMessage(state["route_text"], id=last.id)

        t0 = time.perf_counter()
        output = await agents[agent].ainvoke({"messages": sent}, config)
        new = new_messages(sent, output)
        for m in new:
            if not m.id:
                m.id = str(uuid4())
        return {
            "messages": new,
            "owners": {m.id: agent for m in new},
            "route_log": [{"agent": agent, "dispatch_s": round(time.perf_counter() - t0, 3)}],
            "deferred": deferred_question(output),
        }

    def add_deferred(state: RouterState) -> dict:
        return {"messages": [HumanMessage(state["deferred"], id=str(uuid4()))], "deferred": None}

    def after_route(state: RouterState) -> Literal["dispatch", "end"]:
        return "end" if state["route"] == CLARIFY else "dispatch"

    def after_dispatch(state: RouterState) -> Literal["again", "end"]:
        return "again" if state.get("deferred") else "end"

    g = StateGraph(RouterState)
    g.add_node("route", route)
    g.add_node("dispatch", dispatch)
    g.add_node("add_deferred", add_deferred)
    g.set_entry_point("route")
    g.add_conditional_edges("route", after_route, {"dispatch": "dispatch", "end": END})
    g.add_conditional_edges("dispatch", after_dispatch, {"again": "add_deferred", "end": END})
    g.add_edge("add_deferred", "route")
    graph = g.compile(checkpointer=checkpointer)
    graph.stream_hidden_nodes = HIDDEN_NODES
    return graph
