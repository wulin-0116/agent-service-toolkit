"""级联路由分类器：规则层能确定的直接返回（零成本、零延迟），拿不准的再问快模型。

和 IntentGate 同一个思路。这个模块不依赖服务层，也不依赖 LangGraph 图：
单元测试、评测脚本、auto 路由图都直接调用 classify()。

输出 RouteDecision：
    agent    netops / research / chatbot / clarify
    source   rule / model / fallback（模型出错或输出无法解析时：有上一轮就沿用上一轮，否则交给 chatbot）
    reason   一句话理由，写进路由记录，排查错误时看
    message  去掉 @ 前缀后的用户消息（只有规则层的 @ 指定会改它）
    latency_s
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from router.cards import (
    AGENT_CARDS,
    CLARIFY,
    MENTION_ALIASES,
    ROUTE_CHOICES,
    render_cards,
    render_descriptions,
)

FALLBACK_AGENT = "chatbot"

# ---------------- 规则层 ----------------
# 只放“确定的事”。拿不准的一律交给模型，不要在这里堆关键词——
# 关键词越多，误命中越多，而且评测会因为“规则认识自己写的题”而虚高。

# 我们网络里的网元 / 告警编号。出现编号 = 在问我们网络的具体对象。
# 注意不能用 \b：Python 的 \w 包含中文，“gnb-0003为什么”里 3 和“为”之间不算词边界。
NETWORK_ID_RE = re.compile(
    r"(?<![A-Za-z0-9-])"
    r"(?:gnb-\d{3,}|cell-\d{3,}-\d+|link-[a-z0-9]+(?:-[a-z0-9]+)*|csr-\d+|rtr-[a-z0-9-]+|upf-\d+|alm-\d{3,})"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)
# 开头的 @指定，例如 “@research 北京天气” / “@chat：讲个笑话”
MENTION_RE = re.compile(r"^\s*[@＠](\w+)[\s:：,，]*", re.UNICODE)


@dataclass
class RouteDecision:
    agent: str
    source: Literal["rule", "model", "fallback"]
    reason: str
    message: str
    latency_s: float = 0.0

    def to_log(self) -> dict:
        return {
            "agent": self.agent,
            "source": self.source,
            "reason": self.reason,
            "latency_s": round(self.latency_s, 3),
        }


def rule_route(message: str) -> RouteDecision | None:
    """规则层。命中返回决定，没命中返回 None。"""
    m = MENTION_RE.match(message)
    if m:
        target = MENTION_ALIASES.get(m.group(1).lower())
        if target:
            rest = message[m.end() :].strip() or message.strip()
            return RouteDecision(target, "rule", f"用户指定 @{m.group(1)}", rest)

    hit = NETWORK_ID_RE.search(message)
    if hit:
        return RouteDecision("netops", "rule", f"包含网元/告警编号 {hit.group(0)}", message)
    return None


# ---------------- 模型层 ----------------
SYSTEM_TEMPLATE = """你是一个请求路由器。根据用户的最新一句话，决定交给哪个助手处理。你只做分类，不回答问题。

可选的助手：
{cards}

多轮对话规则：
- 最新一句话本身【没有】独立的领域信号（指代、省略，例如“那影响多少用户”“再详细点”“为什么”），说明是在追问，选上一轮的助手。
- 最新一句话本身【有】明确指向另一个助手的信号（例如在聊告警时突然问“顺便查下明天天气”），说明换了话题，选新的助手。

只输出一行 JSON，不要任何其他文字：
{{"agent": "{choices}", "reason": "不超过 20 个字的理由"}}"""

MAX_HISTORY_TURNS = 3
MAX_SNIPPET_CHARS = 150


def build_system_prompt(variant: str = "cards") -> str:
    """variant：
    cards     完整卡片（最终方案）
    desc      只有一句话描述（评测对照组）
    """
    cards = render_descriptions() if variant == "desc" else render_cards()
    return SYSTEM_TEMPLATE.format(cards=cards, choices=" | ".join(ROUTE_CHOICES))


def _text(m: BaseMessage) -> str:
    c = m.content
    if isinstance(c, str):
        return c
    # content 是 list 时（多模态 / Responses API 格式），只取文字部分
    return " ".join(p.get("text", "") for p in c if isinstance(p, dict)).strip()


def summarize_history(
    history: Sequence[BaseMessage], max_turns: int = MAX_HISTORY_TURNS
) -> list[str]:
    """把最近几轮对话压成几行文字给分类器看。只保留用户消息和助手的最终回答，跳过工具调用。"""
    lines: list[str] = []
    for m in history:
        if isinstance(m, HumanMessage):
            lines.append(f"用户：{_text(m)[:MAX_SNIPPET_CHARS]}")
        elif isinstance(m, AIMessage) and not m.tool_calls and _text(m):
            lines.append(f"助手：{_text(m)[:MAX_SNIPPET_CHARS]}")
    return lines[-2 * max_turns :]


def build_user_prompt(
    message: str, history: Sequence[BaseMessage] = (), last_route: str | None = None
) -> str:
    parts = []
    hist = summarize_history(history)
    if hist:
        parts.append("最近的对话：\n" + "\n".join(hist))
    if last_route:
        parts.append(f"上一轮交给的助手：{last_route}")
    parts.append(f"用户最新一句话：{message}")
    return "\n\n".join(parts)


_JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)


def parse_model_output(text: str) -> tuple[str, str] | None:
    """从模型输出里取出 (agent, reason)。解析失败或 agent 不合法返回 None，由调用方兜底。

    容错：```json 包裹、前后有多余文字、大小写、agent 值带空格。
    """
    if not text:
        return None
    candidates = [text.strip()]
    candidates += _JSON_RE.findall(text)
    for cand in candidates:
        cand = cand.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            obj = json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(obj, dict):
            continue
        agent = str(obj.get("agent", "")).strip().lower()
        if agent in ROUTE_CHOICES:
            return agent, str(obj.get("reason", ""))[:100]
    return None


async def model_route(
    message: str,
    model: BaseChatModel,
    history: Sequence[BaseMessage] = (),
    last_route: str | None = None,
    variant: str = "cards",
    use_context: bool = True,
) -> RouteDecision:
    msgs = [
        SystemMessage(build_system_prompt(variant)),
        HumanMessage(
            build_user_prompt(message, history, last_route)
            if use_context
            else build_user_prompt(message)
        ),
    ]
    # 分类失败时，多轮对话里大概率是追问，沿用上一轮比交给 chatbot 更可能对
    fallback = last_route if last_route in AGENT_CARDS else FALLBACK_AGENT
    try:
        # skip_stream：服务层流式输出时跳过这次调用，用户看不到分类器的 JSON
        resp = await model.ainvoke(msgs, config={"tags": ["skip_stream", "router"]})
    except Exception as e:  # 网络错误、超时：不能让路由失败把整轮对话搞挂
        return RouteDecision(fallback, "fallback", f"分类器调用失败：{type(e).__name__}", message)
    parsed = parse_model_output(_text(resp))
    if parsed is None:
        return RouteDecision(
            fallback, "fallback", f"无法解析分类器输出：{_text(resp)[:60]!r}", message
        )
    agent, reason = parsed
    return RouteDecision(agent, "model", reason, message)


# ---------------- 对外入口 ----------------
async def classify(
    message: str,
    model: BaseChatModel | None,
    history: Sequence[BaseMessage] = (),
    last_route: str | None = None,
    *,
    use_rules: bool = True,
    use_model: bool = True,
    variant: str = "cards",
    use_context: bool = True,
) -> RouteDecision:
    """级联分类。几个开关对应评测里的对比方式：

    只用规则          use_model=False（没命中交给 chatbot）
    模型 + 一句描述    use_rules=False, variant="desc", use_context=False
    模型 + 卡片 + 上下文 use_rules=False
    级联（最终方案）   默认参数
    """
    t0 = time.perf_counter()
    decision: RouteDecision | None = rule_route(message) if use_rules else None
    if decision is None:
        if use_model and model is not None:
            decision = await model_route(message, model, history, last_route, variant, use_context)
        else:
            decision = RouteDecision(
                FALLBACK_AGENT, "fallback", "规则未命中，且未启用模型", message
            )
    decision.latency_s = time.perf_counter() - t0
    return decision


CLARIFY_REPLY = (
    "我不太确定你想让我做什么。你是想：\n"
    "1. 查看或处理【我们网络】的告警、基站、小区状态？\n"
    "2. 上网查最新的资料、新闻或天气？\n"
    "3. 还是问一个通用的问题、聊聊天？\n"
    "可以说得具体一点，也可以在开头加 @netops / @research / @chat 直接指定。"
)

__all__ = [
    "CLARIFY",
    "CLARIFY_REPLY",
    "FALLBACK_AGENT",
    "RouteDecision",
    "build_system_prompt",
    "build_user_prompt",
    "classify",
    "model_route",
    "parse_model_output",
    "rule_route",
    "summarize_history",
]
