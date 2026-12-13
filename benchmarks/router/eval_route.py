"""路由评测：只评“交给谁”这一步，不跑子 Agent。

对比方式（--variants，默认全部）：
    rules         只用规则，没命中交给 chatbot（不调模型）
    desc          快模型 + 一句话描述，不看对话上下文
    cards_ctx     快模型 + 能力卡片 + 对话上下文，不经过规则层
    cascade       规则 → 快模型 + 卡片 + 上下文（最终方案）
    cascade_main  同 cascade，但分类器换成主模型

用法（仓库根目录，PowerShell）：
    uv run python benchmarks/router/eval_route.py --split dev                 # 调卡片时只看开发集
    uv run python benchmarks/router/eval_route.py --split test --repeat 3     # 最终数字
    uv run python benchmarks/router/eval_route.py --cases benchmarks/router/route_cases_external.jsonl --split all
    uv run python benchmarks/router/eval_route.py --variants rules cascade --repeat 1   # 快速试跑

结果：results/route_<时间>.jsonl（每次调用一行）+ results/route_report_<时间>.md
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from router.cards import CLARIFY, ROUTE_CHOICES  # noqa: E402
from router.classifier import classify  # noqa: E402

HERE = Path(__file__).parent
DEFAULT_CASES = HERE / "route_cases.jsonl"
RESULTS_DIR = HERE / "results"
CATEGORIES = ("single", "confuse", "followup", "switch", "vague")
CATEGORY_NAMES = {
    "single": "明确单领域",
    "confuse": "易混淆",
    "followup": "追问（应保持）",
    "switch": "换话题（应切换）",
    "vague": "模糊/越界",
}

VARIANTS: dict[str, dict] = {
    "rules": {"model": None, "kwargs": {"use_model": False}},
    "desc": {
        "model": "router",
        "kwargs": {"use_rules": False, "variant": "desc", "use_context": False},
    },
    "cards_ctx": {"model": "router", "kwargs": {"use_rules": False}},
    "cascade": {"model": "router", "kwargs": {}},
    "cascade_main": {"model": "main", "kwargs": {}},
}


def load_cases(path: Path) -> list[dict]:
    cases = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        c = json.loads(line)
        c.setdefault("history", [])
        c.setdefault("last_route", None)
        c.setdefault("split", "test")
        c.setdefault("category", "external")
        bad = [a for a in c["accept"] if a not in ROUTE_CHOICES]
        if bad or not c["accept"]:
            raise ValueError(f"{path.name}:{n} 非法 accept {c['accept']}")
        cases.append(c)
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name} 有重复 id")
    return cases


def to_messages(history: list[list[str]]):
    return [HumanMessage(t) if role == "user" else AIMessage(t) for role, t in history]


def get_models(names: set[str]):
    from core import get_model, settings
    from router.llm import get_router_model, router_model_name

    models, labels = {}, {}
    if "router" in names:
        models["router"], labels["router"] = get_router_model(), router_model_name()
    if "main" in names:
        models["main"] = get_model(settings.DEFAULT_MODEL)
        labels["main"] = settings.COMPATIBLE_MODEL or str(settings.DEFAULT_MODEL)
    return models, labels


async def run_one(case: dict, variant: str, rep: int, model, sem: asyncio.Semaphore) -> dict:
    spec = VARIANTS[variant]
    async with sem:
        d = await classify(
            case["message"],
            model,
            to_messages(case["history"]),
            case["last_route"],
            **spec["kwargs"],
        )
    return {
        "variant": variant,
        "rep": rep,
        "id": case["id"],
        "split": case["split"],
        "category": case["category"],
        "accept": case["accept"],
        "pred": d.agent,
        "correct": d.agent in case["accept"],
        "source": d.source,
        "model_called": model is not None and d.source != "rule",
        "latency_s": round(d.latency_s, 3),
        "reason": d.reason,
    }


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "-"


def percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * q))] if xs else 0.0


def summarize(records: list[dict]) -> dict:
    """一个 variant 的全部记录 → 指标。准确率按“每次重复”分别算，报均值和最差一次。"""
    reps = sorted({r["rep"] for r in records})
    per_rep = []
    for rep in reps:
        rs = [r for r in records if r["rep"] == rep]
        per_rep.append(sum(r["correct"] for r in rs))
    n_cases = len(records) // len(reps) if reps else 0

    by_cat = defaultdict(lambda: [0, 0])
    for r in records:
        by_cat[r["category"]][0] += r["correct"]
        by_cat[r["category"]][1] += 1

    non_vague = [r for r in records if r["category"] != "vague"]
    rule_hits = [r for r in records if r["source"] == "rule"]
    model_runs = [r for r in records if r.get("model_called")]
    latencies = [r["latency_s"] for r in model_runs]
    confusion = Counter((r["accept"][0], r["pred"]) for r in records)
    return {
        "n_cases": n_cases,
        "reps": len(reps),
        "correct_per_rep": per_rep,
        "mean_correct": statistics.mean(per_rep) if per_rep else 0,
        "worst_correct": min(per_rep) if per_rep else 0,
        "by_category": {k: tuple(v) for k, v in by_cat.items()},
        "false_clarify": (sum(r["pred"] == CLARIFY for r in non_vague), len(non_vague)),
        "rule_hits": (len(rule_hits), len(records)),
        "rule_correct": (sum(r["correct"] for r in rule_hits), len(rule_hits)),
        "model_calls_per_case": len(model_runs) / len(records) if records else 0,
        "fallbacks": sum(r["source"] == "fallback" for r in model_runs),
        # 调用失败后兜底到 chatbot / 上一轮，在偏闲聊的题集上常常“蒙对”，单独统计以免虚高
        "model_failures": sum(r["reason"].startswith("分类器调用失败") for r in model_runs),
        "answered_correct": (
            sum(r["correct"] for r in model_runs if r["source"] == "model"),
            sum(r["source"] == "model" for r in model_runs),
        ),
        "p50": statistics.median(latencies) if latencies else 0.0,
        "p95": percentile(latencies, 0.95),
        "confusion": confusion,
        "errors": [r for r in records if not r["correct"]],
    }


def render_report(summaries: dict[str, dict], meta: dict) -> str:
    lines = [
        f"# 路由评测报告 {meta['time']}",
        "",
        f"- 评测集：`{meta['cases']}`，split = {meta['split']}，共 {meta['n_cases']} 条，每条重复 {meta['repeat']} 次",
        f"- 快模型：{meta['models'].get('router', '-')}；主模型：{meta['models'].get('main', '-')}",
        "",
        "## 总表",
        "",
        "| 方式 | 正确（均值 / 最差一次） | 追问保持 | 换话题切换 | 误澄清 | 规则命中 | 每条模型调用 | P50 / P95 延迟 | 兜底 | 调用失败 | 模型作答时正确 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v, s in summaries.items():
        n = s["n_cases"]
        cat = s["by_category"]
        fu = cat.get("followup", (0, 0))
        sw = cat.get("switch", (0, 0))
        fc = s["false_clarify"]
        rh = s["rule_hits"]
        lines.append(
            f"| {v} | {s['mean_correct']:.1f}/{n} / {s['worst_correct']}/{n} "
            f"| {pct(*fu)} | {pct(*sw)} | {pct(*fc)} | {pct(*rh)} "
            f"| {s['model_calls_per_case']:.2f} | {s['p50']:.1f}s / {s['p95']:.1f}s | {s['fallbacks']} "
            f"| {s['model_failures']} | {pct(*s['answered_correct'])} |"
        )
    lines += [
        "",
        "说明：追问、换话题、误澄清、规则命中按全部重复次数合计。差距小于 3 题时不能说明谁更好。",
        "",
    ]

    lines += [
        "## 分类别正确数",
        "",
        "| 方式 | " + " | ".join(CATEGORY_NAMES.get(c, c) for c in CATEGORIES) + " |",
    ]
    lines.append("|---|" + "---|" * len(CATEGORIES))
    for v, s in summaries.items():
        cells = [pct(*s["by_category"].get(c, (0, 0))) for c in CATEGORIES]
        lines.append(f"| {v} | " + " | ".join(cells) + " |")

    for v, s in summaries.items():
        lines += ["", f"## {v}：混淆矩阵（行 = 标注的首选答案，列 = 预测）", ""]
        labels = list(ROUTE_CHOICES)
        lines.append("| | " + " | ".join(labels) + " |")
        lines.append("|---|" + "---|" * len(labels))
        for a in labels:
            lines.append(
                f"| {a} | " + " | ".join(str(s["confusion"].get((a, p), 0)) for p in labels) + " |"
            )
        errs = s["errors"]
        if errs:
            lines += ["", f"错误 {len(errs)} 次：", ""]
            for e in errs[:40]:
                lines.append(
                    f"- `{e['id']}` 期望 {'/'.join(e['accept'])} → {e['pred']}（{e['source']}）{e['reason']}"
                )
    return "\n".join(lines) + "\n"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    ap.add_argument("--repeat", type=int, default=1)
    # 中转接口并发时明显变慢并超时（4 并发下 26/57 次超时），默认串行，延迟才有参考意义
    ap.add_argument("--concurrency", type=int, default=1)
    args = ap.parse_args()

    cases = load_cases(args.cases)
    if args.split != "all":
        cases = [c for c in cases if c["split"] == args.split]
    if not cases:
        raise SystemExit("没有符合条件的用例")

    models, labels = get_models({VARIANTS[v]["model"] for v in args.variants} - {None})
    sem = asyncio.Semaphore(args.concurrency)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RESULTS_DIR / f"route_{stamp}.jsonl"

    summaries: dict[str, dict] = {}
    with raw_path.open("w", encoding="utf-8") as raw:
        for v in args.variants:
            model = models.get(VARIANTS[v]["model"])
            tasks = [run_one(c, v, rep, model, sem) for rep in range(args.repeat) for c in cases]
            records = []
            for i, fut in enumerate(asyncio.as_completed(tasks), 1):
                r = await fut
                records.append(r)
                raw.write(json.dumps(r, ensure_ascii=False) + "\n")
                print(f"\r  {v:13} {i}/{len(tasks)}", end="", flush=True)
            s = summaries[v] = summarize(records)
            print(
                f"\r  {v:13} 正确 {s['mean_correct']:.1f}/{s['n_cases']}（最差 {s['worst_correct']}）"
                f"  P50 {s['p50']:.1f}s  兜底 {s['fallbacks']}"
            )

    report = render_report(
        summaries,
        {
            "time": stamp,
            "cases": args.cases.name,
            "split": args.split,
            "n_cases": len(cases),
            "repeat": args.repeat,
            "models": labels,
        },
    )
    report_path = RESULTS_DIR / f"route_report_{stamp}.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\n报告：{report_path.relative_to(ROOT)}\n原始记录：{raw_path.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
