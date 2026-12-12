"""子 Agent 能看到哪些历史消息。

路由图的主历史里混着几个 Agent 的消息。直接把整个历史交给另一个 Agent，它会看到不属于自己的
工具调用（别的 Agent 的工具名、参数、结果）。这里提供三种“视图”，第 1 天用真实模型对比后选一种：

    full       全量历史（对照组：看会不会报错、会不会被别人的工具记录干扰）
    shared     只给共享对话：用户消息 + 各 Agent 的最终回答
    two_layer  共享对话 + 这个 Agent 自己以前的工具调用和结果（推荐）

谁产生了哪条消息，由路由图记在 owners（消息 id → Agent 名）里，不写进消息本身——
写进 additional_kwargs / name 可能被发给模型接口，产生副作用。

另外两个工具函数：
    complete_tool_segments  保证“带 tool_calls 的 AIMessage 后面紧跟它全部的 ToolMessage”，
                            否则下一次调模型会报 400
    new_messages            从子 Agent 的返回值里取出本轮新消息。StateGraph 型 Agent 返回完整列表，
                            @entrypoint 型（chatbot）只返回本轮回答，所以按 id 判断，不按长度切片
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

ContextMode = Literal["full", "shared", "two_layer"]
CONTEXT_MODES: tuple[str, ...] = ("full", "shared", "two_layer")


def is_shared(m: BaseMessage) -> bool:
    """共享对话里的消息：用户消息，以及不带工具调用、有文字内容的 AI 回答。"""
    if isinstance(m, HumanMessage):
        return True
    if isinstance(m, AIMessage):
        return not m.tool_calls and bool(m.content)
    return False


def is_tool_segment(m: BaseMessage) -> bool:
    return (isinstance(m, AIMessage) and bool(m.tool_calls)) or isinstance(m, ToolMessage)


def complete_tool_segments(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """去掉不完整的工具段：没有收齐 ToolMessage 的 tool_calls，以及找不到对应调用的 ToolMessage。"""
    out: list[BaseMessage] = []
    i, n = 0, len(messages)
    while i < n:
        m = messages[i]
        if isinstance(m, AIMessage) and m.tool_calls:
            wanted = {tc["id"] for tc in m.tool_calls}
            j = i + 1
            answers: list[BaseMessage] = []
            while j < n and isinstance(messages[j], ToolMessage):
                answers.append(messages[j])
                j += 1
            got = {t.tool_call_id for t in answers}
            if wanted <= got:
                out.append(m)
                out.extend(t for t in answers if t.tool_call_id in wanted)
            i = j
            continue
        if isinstance(m, ToolMessage):  # 孤立的 ToolMessage
            i += 1
            continue
        if isinstance(m, (HumanMessage, AIMessage, SystemMessage)):
            out.append(m)
        i += 1
    return out


def build_context(
    messages: Sequence[BaseMessage],
    agent: str,
    owners: Mapping[str, str] | None = None,
    mode: ContextMode = "two_layer",
) -> list[BaseMessage]:
    """组装交给某个子 Agent 的消息列表，保持原来的时间顺序。"""
    owners = owners or {}
    if mode == "full":
        picked = list(messages)
    elif mode == "shared":
        picked = [m for m in messages if is_shared(m)]
    elif mode == "two_layer":
        picked = [
            m
            for m in messages
            if is_shared(m) or (is_tool_segment(m) and owners.get(m.id or "") == agent)
        ]
    else:
        raise ValueError(f"unknown context mode: {mode}")
    return complete_tool_segments(picked)


def new_messages(sent: Sequence[BaseMessage], output: Mapping) -> list[BaseMessage]:
    """子 Agent 返回值里，本轮新产生的消息（按 id 判断：传进去的消息不算新消息）。"""
    sent_ids = {m.id for m in sent if m.id}
    result = output.get("messages", []) if isinstance(output, Mapping) else []
    return [m for m in result if not (m.id and m.id in sent_ids)]
