"""第 1 天验证：子 Agent 该看到哪些历史消息（方案 4.4）。用真实模型跑，需要 .env 里的 COMPATIBLE_*。

场景（每种上下文做法跑一遍）：
    第 1 轮  netops    “现在网络有什么告警，根因是什么”（会调好几个查询工具）
    第 2 轮  research  “顺便查一下北京明天天气”（会调 WebSearch）
    第 3 轮  netops    “那这次告警一共影响多少用户”（追问）
    第 4 轮  chatbot   “用一句话总结我们刚才聊了什么”

三种做法：
    full       全量历史：netops 会看到 research 的 WebSearch 调用记录，反之亦然
    shared     只给共享对话：所有 Agent 都看不到任何工具记录
    two_layer  共享对话 + 自己以前的工具记录

看什么：
    ① 有没有报错（尤其 full：别人的工具记录发给模型会不会 400）
    ② 第 3 轮 netops 有没有重新调用查询工具（shared 下它看不到上一轮的查询结果，预期会重查）
    ③ 第 3 轮的回答是否用了正确的用户数（仿真数据里 gnb-0003 + gnb-0007 共 6 个小区、约 1038 名用户）
    ④ 每轮耗时

用法（仓库根目录，PowerShell）：
    uv run python benchmarks/router/check_context.py                  # 三种都跑
    uv run python benchmarks/router/check_context.py --mode two_layer # 只跑一种
结果写到 benchmarks/router/results/context_<时间>.json，终端打印汇总表。
不需要 SERPAPI_API_KEY 也能跑：没有 key 时搜索工具返回错误文本，research 照样会产生工具调用记录。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from intentgate import build_guard  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langchain_core.runnables import RunnableConfig  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from agents.chatbot import chatbot  # noqa: E402
from agents.research_assistant import research_assistant  # noqa: E402
from core import get_model, settings  # noqa: E402
from netops.graph import build_netops_graph  # noqa: E402
from netops.risk import NETOPS_POLICY  # noqa: E402
from netops.sim import _SIMS, get_sim  # noqa: E402
from router.classifier import _text  # noqa: E402
from router.context import CONTEXT_MODES, build_context, new_messages  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"

TURNS = [
    ("netops", "现在网络有什么告警，根因是什么？只做诊断，不要执行任何处置操作。"),
    ("research", "顺便查一下北京明天天气"),
    ("netops", "那这次告警一共影响多少用户？"),
    ("chatbot", "用一句话总结我们刚才聊了什么"),
]
QUERY_TOOLS = {
    "list_active_alarms",
    "correlate_alarms",
    "get_topology",
    "get_kpi",
    "get_logs",
    "search_runbook",
}


def _chat_model(config: RunnableConfig):
    return get_model(config["configurable"].get("model", settings.DEFAULT_MODEL))


def make_agents():
    # 只做诊断，不应触发写操作；守卫用 rule，免得多调裁判模型。
    # 给 netops 一个内存 checkpointer：万一模型还是发起了高风险操作，interrupt 能正常暂停而不是报错
    netops = build_netops_graph(
        _chat_model, build_guard("rule", NETOPS_POLICY), checkpointer=InMemorySaver()
    )
    return {"netops": netops, "research": research_assistant, "chatbot": chatbot}


async def run_mode(mode: str, agents: dict) -> dict:
    thread = f"ctx-{mode}-{int(time.time())}"
    _SIMS.pop(thread, None)
    get_sim(thread)
    messages: list = []
    owners: dict[str, str] = {}
    turns = []
    for i, (agent, text) in enumerate(TURNS, 1):
        messages.append(HumanMessage(text))
        sent = build_context(messages, agent, owners, mode)  # type: ignore[arg-type]
        # 每个子 Agent 每轮用独立的 thread，避免它自己的 checkpoint 混进来，只看我们传进去的上下文
        cfg = RunnableConfig(
            configurable={"thread_id": f"{thread}-{i}", "model": settings.DEFAULT_MODEL}
        )
        # netops 的仿真网络按 thread_id 取，这里让它每轮都用同一个仿真
        _SIMS[f"{thread}-{i}"] = get_sim(thread)
        t0 = time.perf_counter()
        rec = {
            "turn": i,
            "agent": agent,
            "user": text,
            "sent_messages": len(sent),
            "sent_foreign_tool_calls": sum(
                1
                for m in sent
                if isinstance(m, AIMessage)
                and m.tool_calls
                and owners.get(m.id or "") not in (None, agent)
            ),
        }
        try:
            out = await asyncio.wait_for(
                agents[agent].ainvoke({"messages": sent}, cfg), timeout=300
            )
            if isinstance(out, dict) and "__interrupt__" in out:
                rec["note"] = "模型发起了需要审批的操作（本脚本不批准），这一轮按未完成记"
            new = new_messages(sent, out)
            calls = [c["name"] for m in new if isinstance(m, AIMessage) for c in m.tool_calls]
            final = next(
                (m for m in reversed(new) if isinstance(m, AIMessage) and not m.tool_calls), None
            )
            for m in new:
                if m.id:
                    owners[m.id] = agent
            messages.extend(new)
            rec.update(
                ok=True,
                tool_calls=calls,
                requeried=bool(set(calls) & QUERY_TOOLS) if i == 3 else None,
                answer=(_text(final) if final else "")[:400],
            )
        except Exception as e:  # noqa: BLE001
            rec.update(
                ok=False,
                error=f"{type(e).__name__}: {e}"[:400],
                trace=traceback.format_exc(limit=3)[-800:],
            )
            messages.append(AIMessage(f"(第 {i} 轮出错)"))
        rec["seconds"] = round(time.perf_counter() - t0, 1)
        turns.append(rec)
        status = "OK " if rec.get("ok") else "ERR"
        print(
            f"  [{mode:9}] 第{i}轮 {agent:8} {status} {rec['seconds']:6.1f}s "
            f"发送{rec['sent_messages']:2}条(他人工具调用{rec['sent_foreign_tool_calls']}) "
            f"工具{rec.get('tool_calls', '-')}"
        )
    return {"mode": mode, "turns": turns}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=CONTEXT_MODES, action="append", help="可重复；不填则三种都跑")
    args = ap.parse_args()
    modes = args.mode or list(CONTEXT_MODES)

    print(f"模型：{settings.DEFAULT_MODEL}（COMPATIBLE_MODEL={settings.COMPATIBLE_MODEL}）")
    agents = make_agents()
    results = []
    for mode in modes:
        print(f"\n== {mode} ==")
        results.append(await run_mode(mode, agents))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"context_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n汇总")
    print(f"{'做法':10} {'报错轮数':>6} {'第3轮重查':>8} {'总耗时s':>8}  第3轮回答（前60字）")
    for r in results:
        errs = sum(1 for t in r["turns"] if not t.get("ok"))
        t3 = r["turns"][2]
        total = sum(t["seconds"] for t in r["turns"])
        print(
            f"{r['mode']:10} {errs:>6} {str(t3.get('requeried')):>8} {total:>8.1f}  "
            f"{(t3.get('answer') or t3.get('error', ''))[:60]!r}"
        )
    print(f"\n详细结果：{path.relative_to(ROOT)}")
    print(
        "判断标准：选“不报错”里第 3 轮不重查、回答正确的那种；如果 shared 也不重查且答对，用 shared（更简单）。"
    )


if __name__ == "__main__":
    asyncio.run(main())
