"""第 1 天冒烟：路由分类器在真实快模型上能不能用、有多快。不是正式评测（正式评测在第 4 天）。

12 条小样例，覆盖：规则命中、单领域、易混淆、clarify、多轮追问、多轮换话题。
每条跑 --repeat 次（默认 2），看结果稳不稳、延迟多少。

用法（仓库根目录，PowerShell）：
    uv run python benchmarks/router/check_classifier.py
    uv run python benchmarks/router/check_classifier.py --repeat 3
    uv run python benchmarks/router/check_classifier.py --main-model   # 分类器改用主模型，对比延迟

.env 里先配 ROUTER_MODEL（同一个中转接口上的快模型名，例如 mini / flash 档）；不配则用默认模型。
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from core import get_model, settings  # noqa: E402
from router.classifier import classify  # noqa: E402
from router.llm import get_router_model, router_model_name  # noqa: E402

ALARM_HISTORY = [
    HumanMessage("现在网络有什么告警"),
    AIMessage("当前 5 条告警，根因是 link-agg01-csr01 闪断，导致 gnb-0003、gnb-0007 退服。"),
]

# (说明, 用户消息, 历史, 上一轮路由, 可接受的结果)
CASES = [
    ("规则：编号", "gnb-0003 为什么掉线了", [], None, {"netops"}),
    ("规则：@指定", "@research 5G 是什么", [], None, {"research"}),
    ("单领域", "现在网络有什么告警", [], None, {"netops"}),
    ("单领域", "北京明天天气怎么样", [], None, {"research"}),
    ("单领域", "给我讲个笑话", [], None, {"chatbot"}),
    ("混淆", "基站掉线一般有哪些常见原因", [], None, {"chatbot", "research"}),
    ("混淆", "最近有没有运营商大规模断网的新闻", [], None, {"research"}),
    ("混淆", "5G NR 是什么", [], None, {"chatbot", "research"}),
    ("clarify", "帮我查一下", [], None, {"clarify"}),
    ("追问", "那影响多少用户", ALARM_HISTORY, "netops", {"netops"}),
    ("追问", "为什么不直接重启基站", ALARM_HISTORY, "netops", {"netops"}),
    ("换话题", "顺便查下明天北京天气", ALARM_HISTORY, "netops", {"research"}),
]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--main-model", action="store_true", help="分类器用主模型（对照）")
    args = ap.parse_args()

    model = get_model(settings.DEFAULT_MODEL) if args.main_model else get_router_model()
    name = (
        f"main({settings.COMPATIBLE_MODEL or settings.DEFAULT_MODEL})"
        if args.main_model
        else router_model_name()
    )
    print(f"分类模型：{name}    每条重复 {args.repeat} 次\n")

    correct = total = 0
    model_latencies: list[float] = []
    all_latencies: list[float] = []
    fallbacks = 0
    for label, msg, hist, last, ok in CASES:
        results = []
        for _ in range(args.repeat):
            d = await classify(msg, model, hist, last)
            results.append(d)
            all_latencies.append(d.latency_s)
            total += 1
            correct += d.agent in ok
            if d.source == "model":
                model_latencies.append(d.latency_s)
            fallbacks += d.source == "fallback"
        agents = "/".join(r.agent for r in results)
        sources = "/".join(r.source for r in results)
        mark = "✓" if all(r.agent in ok for r in results) else "✗"
        lat = max(r.latency_s for r in results)
        shown = next((r for r in results if r.source == "fallback"), results[0])
        print(
            f"{mark} [{label:6}] {msg[:22]:24} → {agents:22} {sources:16} "
            f"{lat:5.1f}s  {shown.reason[:30]}"
        )

    print(f"\n正确 {correct}/{total}   兜底（模型出错或输出无法解析）{fallbacks} 次")
    if model_latencies:
        lat = sorted(model_latencies)
        p95 = lat[min(len(lat) - 1, int(len(lat) * 0.95))]
        print(
            f"模型分类延迟（只算成功的调用）：P50 {statistics.median(lat):.1f}s  P95 {p95:.1f}s  "
            f"（共 {len(lat)} 次）"
        )
    print(f"含超时在内的最长一次：{max(all_latencies):.1f}s")
    print("规则命中的 2 条延迟约为 0。")
    print("\n兜底的 reason：Timeout 类是中转接口慢；“无法解析”是模型没按 JSON 输出，把那行贴给我。")


if __name__ == "__main__":
    asyncio.run(main())
