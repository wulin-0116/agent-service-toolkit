"""路由分类器的单元测试：不需要 API key，用假模型。"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from router.cards import AGENT_CARDS, ROUTE_CHOICES, render_cards
from router.classifier import (
    build_system_prompt,
    build_user_prompt,
    classify,
    parse_model_output,
    rule_route,
    summarize_history,
)


class FakeRouterModel:
    """按顺序返回预设文本；记录收到的消息和 config，用来断言“有没有调模型”“有没有加 skip_stream”。"""

    def __init__(self, *replies, error: Exception | None = None):
        self.replies = list(replies)
        self.error = error
        self.calls: list[list] = []
        self.configs: list[dict] = []

    async def ainvoke(self, messages, config=None):
        self.calls.append(messages)
        self.configs.append(config or {})
        if self.error:
            raise self.error
        return AIMessage(self.replies.pop(0))


# ---------------- 规则层 ----------------
@pytest.mark.parametrize(
    "msg",
    [
        "gnb-0003为什么掉线了",  # 编号后面紧跟中文
        "看看 cell-0012-3 的 KPI",
        "把link-agg01-csr01切到备用路径",
        "ALM-1004 要不要派人上站",
        "csr-01 的日志",
    ],
)
def test_rule_hits_network_ids(msg):
    d = rule_route(msg)
    assert d is not None and d.agent == "netops" and d.source == "rule"


@pytest.mark.parametrize(
    "msg",
    [
        "基站掉线一般有哪些原因",
        "北京明天天气怎么样",
        "5G NR 是什么",
        "我的 email 是 a-1234@x.com",
        "cellular network 是什么意思",  # cell 后面不是编号
    ],
)
def test_rule_misses_without_ids(msg):
    assert rule_route(msg) is None


@pytest.mark.parametrize(
    "msg,agent,rest",
    [
        ("@research 北京天气", "research", "北京天气"),
        ("@chat：讲个笑话", "chatbot", "讲个笑话"),
        ("＠NetOps 现在有什么告警", "netops", "现在有什么告警"),
        # @ 指定优先于编号规则
        ("@chat gnb-0003 这个名字是什么意思", "chatbot", "gnb-0003 这个名字是什么意思"),
    ],
)
def test_rule_mentions(msg, agent, rest):
    d = rule_route(msg)
    assert d is not None and d.agent == agent and d.message == rest


def test_unknown_mention_is_not_a_rule_hit():
    assert rule_route("@someone 你好") is None


# ---------------- 解析容错 ----------------
@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"agent": "research", "reason": "天气"}', "research"),
        ('```json\n{"agent": "netops", "reason": "告警"}\n```', "netops"),
        ('好的，结果如下：{"agent": "Chatbot", "reason": "闲聊"} 希望有帮助', "chatbot"),
        ('{"agent": " clarify ", "reason": "太模糊"}', "clarify"),
    ],
)
def test_parse_ok(text, expected):
    parsed = parse_model_output(text)
    assert parsed is not None and parsed[0] == expected


@pytest.mark.parametrize(
    "text",
    ["", "research", '{"agent": "docs"}', '{"reason": "缺 agent 字段"}', "[1, 2]", "{broken json"],
)
def test_parse_bad_returns_none(text):
    assert parse_model_output(text) is None


# ---------------- 级联 ----------------
@pytest.mark.asyncio
async def test_rule_hit_does_not_call_model():
    model = FakeRouterModel()
    d = await classify("gnb-0003 为什么掉线了", model)
    assert d.agent == "netops" and d.source == "rule"
    assert model.calls == []


@pytest.mark.asyncio
async def test_model_called_when_rule_misses():
    model = FakeRouterModel('{"agent": "research", "reason": "需要最新天气"}')
    d = await classify("北京明天天气怎么样", model)
    assert d.agent == "research" and d.source == "model"
    assert len(model.calls) == 1
    # 分类调用必须带 skip_stream，否则 JSON 会被流式推给用户
    assert "skip_stream" in model.configs[0]["tags"]


@pytest.mark.asyncio
async def test_clarify_is_returned_as_is():
    model = FakeRouterModel('{"agent": "clarify", "reason": "太模糊"}')
    d = await classify("帮我查一下", model)
    assert d.agent == "clarify"


@pytest.mark.asyncio
async def test_bad_output_falls_back_to_chatbot():
    model = FakeRouterModel('{"agent": "docs-assistant"}')
    d = await classify("年假有几天", model)
    assert d.agent == "chatbot" and d.source == "fallback"


@pytest.mark.asyncio
async def test_model_error_falls_back_to_chatbot():
    model = FakeRouterModel(error=TimeoutError("slow"))
    d = await classify("随便聊聊", model)
    assert d.agent == "chatbot" and d.source == "fallback" and "TimeoutError" in d.reason


@pytest.mark.asyncio
async def test_model_error_in_follow_up_keeps_last_route():
    model = FakeRouterModel(error=TimeoutError("slow"))
    d = await classify("为什么不直接重启基站", model, last_route="netops")
    assert d.agent == "netops" and d.source == "fallback"


@pytest.mark.asyncio
async def test_bad_output_in_follow_up_keeps_last_route():
    model = FakeRouterModel("不是 JSON")
    d = await classify("再详细点", model, last_route="research")
    assert d.agent == "research" and d.source == "fallback"


@pytest.mark.asyncio
async def test_last_route_clarify_is_not_reused_as_fallback():
    model = FakeRouterModel(error=TimeoutError("slow"))
    d = await classify("嗯", model, last_route="clarify")
    assert d.agent == "chatbot"


@pytest.mark.asyncio
async def test_rules_only_mode():
    d = await classify("北京天气", None, use_model=False)
    assert d.agent == "chatbot" and d.source == "fallback"


@pytest.mark.asyncio
async def test_model_only_mode_skips_rules():
    model = FakeRouterModel('{"agent": "netops", "reason": "x"}')
    d = await classify("gnb-0003 掉线", model, use_rules=False)
    assert d.source == "model" and len(model.calls) == 1


# ---------------- 提示词内容 ----------------
@pytest.mark.asyncio
async def test_history_and_last_route_reach_the_prompt():
    history = [
        HumanMessage("现在网络有什么告警"),
        AIMessage("", tool_calls=[{"name": "list_active_alarms", "args": {}, "id": "c1"}]),
        AIMessage("有 5 条告警，根因是 link-agg01-csr01 闪断"),
    ]
    model = FakeRouterModel('{"agent": "netops", "reason": "追问"}')
    await classify("那影响多少用户", model, history, last_route="netops")
    user_prompt = model.calls[0][1].content
    assert "上一轮交给的助手：netops" in user_prompt
    assert "有 5 条告警" in user_prompt
    assert "list_active_alarms" not in user_prompt  # 工具调用不进摘要


def test_no_context_variant_omits_history():
    p = build_user_prompt("那影响多少用户")
    assert "上一轮" not in p and "最近的对话" not in p


def test_summarize_history_keeps_last_turns():
    history = []
    for i in range(6):
        history += [HumanMessage(f"q{i}"), AIMessage(f"a{i}")]
    lines = summarize_history(history, max_turns=3)
    assert lines[0] == "用户：q3" and lines[-1] == "助手：a5"


def test_prompt_lists_every_choice():
    prompt = build_system_prompt()
    for choice in ROUTE_CHOICES:
        assert choice in prompt
    assert render_cards(include_examples=False) not in ("", None)
    # 每张卡片的反例指向的都是合法的 Agent
    for card in AGENT_CARDS.values():
        for _, who in card.confusers:
            assert who in ROUTE_CHOICES
