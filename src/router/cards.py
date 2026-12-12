"""能力卡片：路由分类器靠它判断“这句话该交给谁”。

注册表里每个 Agent 只有一句英文描述，信息不够区分容易混淆的问题，所以路由器单独维护一份卡片：
    can       能做什么
    cannot    不能做什么（写清边界，减少误分）
    examples  正例：应该交给它的问题
    confusers 反例：看起来像、但不该交给它的问题，以及应该交给谁

调卡片的规则：只看开发集的错误来改，不看测试集（见方案 7.2）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

CLARIFY = "clarify"


@dataclass(frozen=True)
class AgentCard:
    key: str  # 路由结果里用的名字，同时也是 auto 路由图里子 Agent 的名字
    title: str  # 前端“已交给：XX”标签上显示的中文名
    can: str
    cannot: str
    examples: list[str] = field(default_factory=list)
    confusers: list[tuple[str, str]] = field(default_factory=list)  # (问题, 应交给谁)


AGENT_CARDS: dict[str, AgentCard] = {
    "netops": AgentCard(
        key="netops",
        title="NetOps 告警诊断助手",
        can=(
            "查询和诊断【我们自己的】5G 无线与传输网络的实时状态：当前告警、告警关联、拓扑、"
            "KPI、设备日志、处置手册；在用户要求时执行处置（确认告警、开工单、复位小区、"
            "重启基站、切换传输路径），高风险操作需要人工审批。"
        ),
        cannot=(
            "不回答与我们网络当前状态无关的通用通信知识；不联网搜索新闻、标准、天气等外部信息。"
        ),
        examples=[
            "现在网络有什么告警",
            "gnb-0003 为什么掉线了",
            "ALM-1004 是什么问题，要不要派人上站",
            "cell-0012-3 的 KPI 怎么样",
            "把 link-agg01-csr01 切到备用路径",
        ],
        confusers=[
            ("基站掉线一般有哪些常见原因", "chatbot"),
            ("最近有没有运营商大规模断网的新闻", "research"),
            ("驻波比高是什么意思", "chatbot"),
        ],
    ),
    "research": AgentCard(
        key="research",
        title="联网研究助手",
        can=(
            "联网搜索需要最新信息或外部事实的问题：新闻、行业动态、产品与价格、天气、"
            "标准和论文的最新进展；带计算器，适合需要精确计算的问题。"
        ),
        cannot="看不到我们网络的告警、拓扑、日志，也不能对网络设备做任何操作。",
        examples=[
            "北京明天天气怎么样",
            "最近有什么 5G 安全漏洞的新闻",
            "3GPP Release 20 现在进展到哪了",
            "算一下 3.5GHz 信号的波长是多少米",
            "现在美元兑人民币汇率是多少",
        ],
        confusers=[
            ("现在网络有什么告警", "netops"),
            ("什么是 5G 网络切片", "chatbot"),
        ],
    ),
    "chatbot": AgentCard(
        key="chatbot",
        title="通用助手",
        can=(
            "闲聊、写作、翻译、解释概念、讲解不依赖最新信息的通用知识（包括通信原理和术语）；"
            "其他 Agent 都不合适时的兜底。"
        ),
        cannot="不能联网，不知道最新消息；看不到我们网络的实时状态。",
        examples=[
            "你好，你能做什么",
            "什么是 5G 网络切片",
            "基站掉线一般有哪些常见原因",
            "帮我把这段话翻译成英文：链路闪断导致两个基站退服",
            "给我讲个笑话",
        ],
        confusers=[
            ("gnb-0007 的日志里有什么异常", "netops"),
            ("今天有什么科技新闻", "research"),
        ],
    ),
}

# 需要反问澄清的情况：信息太少，猜哪个 Agent 都可能错
CLARIFY_EXAMPLES: list[str] = [
    "帮我查一下",
    "这个怎么处理",
    "有什么最新情况",
]

ROUTE_CHOICES: tuple[str, ...] = (*AGENT_CARDS.keys(), CLARIFY)

# 规则层 / 前端共用：@ 指定的别名
MENTION_ALIASES: dict[str, str] = {
    "netops": "netops",
    "noc": "netops",
    "research": "research",
    "search": "research",
    "chat": "chatbot",
    "chatbot": "chatbot",
}


def render_cards(include_examples: bool = True, include_confusers: bool = True) -> str:
    """把卡片渲染成分类器提示词的一部分。两个开关留给评测里的对比实验用。"""
    blocks = []
    for c in AGENT_CARDS.values():
        lines = [f"### {c.key}（{c.title}）", f"能做：{c.can}", f"不能做：{c.cannot}"]
        if include_examples and c.examples:
            lines.append("应该交给它：" + "；".join(f"“{q}”" for q in c.examples))
        if include_confusers and c.confusers:
            lines.append("不该交给它：" + "；".join(f"“{q}”→ {who}" for q, who in c.confusers))
        blocks.append("\n".join(lines))
    clarify = [f"### {CLARIFY}", "信息太少、交给哪个都可能答非所问时，选它，系统会反问用户。"]
    if include_examples:
        clarify.append("例如：" + "；".join(f"“{q}”" for q in CLARIFY_EXAMPLES))
    blocks.append("\n".join(clarify))
    return "\n\n".join(blocks)


def render_descriptions() -> str:
    """只给一句话描述，评测里的“零样本”对照组用。"""
    lines = [f"- {c.key}：{c.can}" for c in AGENT_CARDS.values()]
    lines.append(f"- {CLARIFY}：信息不够，需要反问用户")
    return "\n".join(lines)
