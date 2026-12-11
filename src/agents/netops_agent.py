"""把 netops 图接进服务：传入真实模型、IntentGate 守卫和审计日志。

NETOPS_GUARD 环境变量选择守卫：
    cascade（默认）规则 + LLM 裁判
    rule            只用规则（不额外调模型，规则拿不准就拦）
    none            不做 IntentGate 检查（只剩人工审批），评测时当对照组
裁判复用 .env 里的 COMPATIBLE_* 中转接口。
"""

import logging
import os

from intentgate import DecisionLog, build_guard
from langchain_core.runnables import RunnableConfig

from core import get_model, settings
from netops.graph import build_netops_graph
from netops.risk import NETOPS_POLICY

logger = logging.getLogger(__name__)


def _make_guard():
    kind = os.getenv("NETOPS_GUARD", "cascade")
    if kind in ("none", "rule"):
        return build_guard(kind, NETOPS_POLICY)
    if not (settings.COMPATIBLE_BASE_URL and settings.COMPATIBLE_MODEL):
        logger.warning("COMPATIBLE_* not configured, NetOps guard falls back to rule-only")
        return build_guard("rule", NETOPS_POLICY)
    from openai import OpenAI

    client = OpenAI(
        base_url=settings.COMPATIBLE_BASE_URL,
        api_key=settings.COMPATIBLE_API_KEY.get_secret_value() if settings.COMPATIBLE_API_KEY else "",
        timeout=30,
    )
    return build_guard(kind, NETOPS_POLICY, client=client, model=settings.COMPATIBLE_MODEL)


def _get_chat_model(config: RunnableConfig):
    return get_model(config["configurable"].get("model", settings.DEFAULT_MODEL))


netops_assistant = build_netops_graph(
    get_chat_model=_get_chat_model,
    guard=_make_guard(),
    audit=DecisionLog(os.getenv("NETOPS_AUDIT_PATH", "logs/netops_audit.jsonl"), tag="netops"),
)
netops_assistant.name = "netops-assistant"
