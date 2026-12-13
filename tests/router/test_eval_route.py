"""路由评测集的格式校验和指标计算，不调模型。"""

import importlib.util
from collections import Counter
from pathlib import Path

import pytest

from router.cards import AGENT_CARDS, CLARIFY_EXAMPLES

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "eval_route", ROOT / "benchmarks/router/eval_route.py"
)
eval_route = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_route)


@pytest.fixture(scope="module")
def cases():
    return eval_route.load_cases(eval_route.DEFAULT_CASES)


def test_cases_are_balanced(cases):
    assert len(cases) == 66
    for cat in eval_route.CATEGORIES:
        splits = Counter(c["split"] for c in cases if c["category"] == cat)
        assert abs(splits["dev"] - splits["test"]) <= 1, (cat, splits)


def test_cases_do_not_copy_card_examples(cases):
    card_text = set(CLARIFY_EXAMPLES)
    for card in AGENT_CARDS.values():
        card_text |= set(card.examples) | {q for q, _ in card.confusers}
    copied = [c["id"] for c in cases if c["message"] in card_text]
    assert copied == []


def test_multi_turn_cases_have_history(cases):
    for c in cases:
        if c["category"] in ("followup", "switch"):
            assert c["history"] and c["last_route"], c["id"]


def test_switch_cases_expect_a_different_agent(cases):
    for c in cases:
        if c["category"] == "switch":
            assert c["last_route"] not in c["accept"], c["id"]


def test_bad_accept_label_is_rejected(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"id": "x", "message": "hi", "accept": ["docs"]}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        eval_route.load_cases(p)


def rec(rep, cid, cat, accept, pred, source="model", latency=1.0):
    return {
        "rep": rep,
        "id": cid,
        "category": cat,
        "accept": accept,
        "pred": pred,
        "correct": pred in accept,
        "source": source,
        "model_called": source != "rule",
        "latency_s": latency,
        "reason": "",
    }


def test_summarize_counts():
    records = [
        rec(0, "a", "single", ["netops"], "netops", "rule", 0.0),
        rec(0, "b", "followup", ["netops"], "chatbot"),
        rec(0, "c", "single", ["research"], "clarify"),
        rec(1, "a", "single", ["netops"], "netops", "rule", 0.0),
        rec(1, "b", "followup", ["netops"], "netops"),
        rec(1, "c", "single", ["research"], "research", "fallback", 12.0),
    ]
    s = eval_route.summarize(records)
    assert s["n_cases"] == 3 and s["correct_per_rep"] == [1, 3]
    assert s["mean_correct"] == 2 and s["worst_correct"] == 1
    assert s["by_category"]["followup"] == (1, 2)
    assert s["false_clarify"] == (1, 6)
    assert s["rule_hits"] == (2, 6) and s["rule_correct"] == (2, 2)
    assert s["fallbacks"] == 1
    assert s["model_failures"] == 0
    assert s["answered_correct"] == (1, 3)
    assert s["model_calls_per_case"] == 4 / 6
    assert s["confusion"][("research", "clarify")] == 1
    report = eval_route.render_report(
        {"cascade": s},
        {"time": "t", "cases": "x", "split": "test", "n_cases": 3, "repeat": 2, "models": {}},
    )
    assert "| cascade | 2.0/3 / 1/3 |" in report
