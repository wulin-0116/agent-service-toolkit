"""auto：统一入口，自动把问题交给 netops / research / chatbot 之一。

直接 import 各 Agent 图，不经过 agents.py，避免循环导入。
"""

from agents.chatbot import chatbot
from agents.netops_agent import netops_assistant
from agents.research_assistant import research_assistant
from router.graph import build_router_graph
from router.llm import get_router_model

auto_agent = build_router_graph(
    agents={"netops": netops_assistant, "research": research_assistant, "chatbot": chatbot},
    get_router_model=get_router_model,
)
auto_agent.name = "auto"
