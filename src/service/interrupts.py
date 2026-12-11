"""把 LangGraph interrupt 的值转成可以推给前端的消息。

原来 service.py 写的是 AIMessage(content=interrupt.value)，只支持字符串。
NetOps 的审批请求是一个 dict（工具、参数、爆炸半径、IntentGate 理由），塞进 AIMessage 会校验失败。
这里改成：字符串照旧走 AIMessage；dict 走 role="custom" 的 ChatMessage，
utils.langchain_to_chat_message 会把它转成 type="custom"、custom_data=该 dict 的消息，
Streamlit 据此画审批卡片。interrupt-agent 等原有 agent 行为不变。
"""

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.messages import ChatMessage as LangchainChatMessage


def interrupt_to_message(value: Any) -> BaseMessage:
    if isinstance(value, dict):
        return LangchainChatMessage(role="custom", content=[value])
    return AIMessage(content=str(value))
