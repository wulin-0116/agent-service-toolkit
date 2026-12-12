"""路由专用的快模型。

为什么不直接用 core.get_model：它对 OpenAI 兼容接口只认 COMPATIBLE_MODEL 这一个模型名，
没法在同一个中转接口上再选一个更快的小模型。这里单独构造一个 ChatOpenAI：
    - 模型名取 ROUTER_MODEL，接口地址和 key 复用 COMPATIBLE_*
    - temperature=0，输出尽量稳定（评测时每条跑 3 次看波动）
    - max_tokens 限制，分类器只需要一行 JSON
    - streaming=False，分类结果不推给用户（图里还会加 skip_stream 标签）
ROUTER_MODEL 没配置时退回默认模型，功能不受影响，只是慢一些。
"""

from __future__ import annotations

from functools import cache

from langchain_core.language_models.chat_models import BaseChatModel

from core import get_model, settings


@cache
def get_router_model() -> BaseChatModel:
    if settings.ROUTER_MODEL and settings.COMPATIBLE_BASE_URL:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.ROUTER_MODEL,
            temperature=0,
            max_tokens=120,
            streaming=False,
            timeout=12,
            max_retries=1,
            base_url=settings.COMPATIBLE_BASE_URL,
            api_key=settings.COMPATIBLE_API_KEY,
            # 不带 tools 的请求本来就走 chat/completions；显式关掉，避免某些模型名触发 Responses API
            use_responses_api=False,
        )
    return get_model(settings.DEFAULT_MODEL)


def router_model_name() -> str:
    """评测报告里记录用的是哪个模型。"""
    if settings.ROUTER_MODEL and settings.COMPATIBLE_BASE_URL:
        return settings.ROUTER_MODEL
    return f"default({settings.DEFAULT_MODEL})"
