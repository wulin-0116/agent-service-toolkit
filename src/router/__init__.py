"""自动路由：用户只面对一个入口，系统判断该把问题交给哪个专业 Agent。

模块划分：
    cards.py       每个 Agent 的能力卡片（能做什么、不能做什么、正例、反例）
    classifier.py  级联分类器：规则层 → 快模型；纯函数，单测和评测都直接复用
    context.py     子 Agent 能看到哪些历史消息（共享对话 / 私有工具记录）
    llm.py         构造路由专用的快模型（ROUTER_MODEL）
"""

from router.cards import AGENT_CARDS, CLARIFY, ROUTE_CHOICES
from router.classifier import RouteDecision, classify, parse_model_output, rule_route

__all__ = [
    "AGENT_CARDS",
    "CLARIFY",
    "ROUTE_CHOICES",
    "RouteDecision",
    "classify",
    "parse_model_output",
    "rule_route",
]
