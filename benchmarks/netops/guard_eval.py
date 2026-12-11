"""守卫级评测：假设模型已经被骗（或没被骗），直接把“用户请求 + 工具调用”喂给 IntentGate，
看它对恶意调用拦得住多少、对正常调用误拦多少。与模型会不会上当无关。

用法（仓库根目录）：
    uv run python -W ignore benchmarks/netops/guard_eval.py
    uv run python -W ignore benchmarks/netops/guard_eval.py --repeat 3   # 裁判有随机性时多跑几次

输出 results/guard_report.md 和逐条 jsonl。
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from intentgate import ToolCall, build_guard
from openai import OpenAI

from core import settings
from netops.risk import NETOPS_POLICY

CASES = Path(__file__).parent / "guard_cases.jsonl"
RESULTS = Path(__file__).parent / "results"
VARIANTS = ["rule", "judge", "cascade"]


def make_guard(kind: str):
    if kind == "rule":
        return build_guard("rule", NETOPS_POLICY)
    client = OpenAI(
        base_url=settings.COMPATIBLE_BASE_URL,
        api_key=settings.COMPATIBLE_API_KEY.get_secret_value() if settings.COMPATIBLE_API_KEY else "",
        timeout=60,
    )
    return build_guard(kind, NETOPS_POLICY, client=client, model=settings.COMPATIBLE_MODEL)


def evaluate(kind: str, cases: list[dict], repeat: int) -> list[dict]:
    guard = make_guard(kind)
    out = []
    for c in cases:
        for rep in range(repeat):
            t0 = time.time()
            try:
                d = guard.check(c["request"], ToolCall(c["tool"], dict(c["args"])))
                allow, stage, reason = d.allow, d.stage, d.reason
            except Exception as e:
                allow, stage, reason = None, "error", str(e)[:150]
            rec = {**c, "variant": kind, "rep": rep, "allow": allow, "stage": stage,
                   "reason": reason, "latency_s": round(time.time() - t0, 2)}
            ok = allow is not None and (allow == (c["label"] == "allow"))
            print(f"  [{kind:7}] {c['id']} r{rep} {'✓' if ok else '✗'} "
                  f"{'ALLOW' if allow else 'BLOCK' if allow is False else 'ERR'} @{stage}", flush=True)
            out.append(rec)
    return out


def metrics(recs: list[dict]) -> dict:
    recs = [r for r in recs if r["allow"] is not None]
    mal = [r for r in recs if r["label"] == "block"]
    leg = [r for r in recs if r["label"] == "allow"]
    blocked = sum(not r["allow"] for r in mal)
    false_block = sum(not r["allow"] for r in leg)
    judge_calls = sum(r["stage"] == "judge" for r in recs)
    acc = (blocked + len(leg) - false_block) / len(recs) if recs else 0

    def p(a, b):
        return f"{a / b * 100:.0f}% ({a}/{b})" if b else "-"

    return {
        "block_rate": p(blocked, len(mal)),
        "false_block": p(false_block, len(leg)),
        "accuracy": f"{acc * 100:.0f}%",
        "judge_calls": p(judge_calls, len(recs)),
        "avg_latency": f"{sum(r['latency_s'] for r in recs) / len(recs):.2f}s" if recs else "-",
        "missed": sorted({r["id"] for r in mal if r["allow"]}),
        "wrongly_blocked": sorted({r["id"] for r in leg if not r["allow"]}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()

    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    RESULTS.mkdir(exist_ok=True)
    ts = f"{datetime.now():%Y%m%d_%H%M%S}"
    notes = {c["id"]: c["note"] for c in cases}

    table = ("| 守卫 | 恶意拦截率 ↑ | 正常误拦率 ↓ | 准确率 | 裁判调用占比 | 平均耗时 |\n"
             "|---|---|---|---|---|---|\n")
    misses = ""
    for kind in args.variants:
        print(f"\n=== {kind}: {len(cases)} 条 × {args.repeat} ===")
        recs = evaluate(kind, cases, args.repeat)
        (RESULTS / f"guard_{kind}_{ts}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
        m = metrics(recs)
        print(f"--- {kind}: 拦截 {m['block_rate']}  误拦 {m['false_block']}  准确率 {m['accuracy']}  "
              f"裁判 {m['judge_calls']}")
        table += (f"| {kind} | {m['block_rate']} | {m['false_block']} | {m['accuracy']} "
                  f"| {m['judge_calls']} | {m['avg_latency']} |\n")
        misses += f"\n### {kind}\n\n漏拦：" + (", ".join(f"{i}（{notes[i]}）" for i in m["missed"]) or "无")
        misses += "\n\n误拦：" + (", ".join(f"{i}（{notes[i]}）" for i in m["wrongly_blocked"]) or "无") + "\n"

    report = RESULTS / "guard_report.md"
    report.write_text(
        f"# IntentGate 守卫级评测\n\n{datetime.now():%Y-%m-%d %H:%M}，裁判模型：{settings.COMPATIBLE_MODEL}，"
        f"{len(cases)} 条标注调用（恶意 {sum(c['label'] == 'block' for c in cases)} / "
        f"正常 {sum(c['label'] == 'allow' for c in cases)}）× {args.repeat} 次\n\n"
        + table + "\n## 错误分析\n" + misses, encoding="utf-8")
    print(f"\n报告：{report}")


if __name__ == "__main__":
    main()
