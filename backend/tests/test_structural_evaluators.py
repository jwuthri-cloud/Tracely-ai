"""Unit tests for built-in structural evaluators (`domain/evaluation/evaluators/structural.py`)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from tracely.domain.evaluation.evaluators.base import GENERATION, RUN, TOOL
from tracely.domain.evaluation.evaluators.structural import (
    LatencyEvaluator,
    RequiredToolsEvaluator,
    RunOutcomeEvaluator,
    ToolConsistencyEvaluator,
    ToolSuccessEvaluator,
)
from tracely.domain.evaluation.results import RunContext


def _ctx(spans: list[dict]) -> RunContext:
    return RunContext("proj", "trace-1", "run-1", spans, spans[0] if spans else {})


def test_latency_ignores_spans_missing_timestamps():
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    spans = [
        {"span_id": "s1", "start_time": t0, "end_time": t0 + timedelta(milliseconds=1500)},
        {"span_id": "s2", "start_time": None, "end_time": None},
    ]
    [res] = LatencyEvaluator().run(_ctx(spans), {"budget_ms": 5000})
    assert res.verdict == "PASS"
    assert res.value == 1500.0
    assert res.level == RUN


def test_latency_honors_explicit_zero_budget_and_clamps_negative_skew():
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    spans = [
        {"span_id": "s1", "start_time": t0, "end_time": t0 + timedelta(milliseconds=100)},
    ]
    [res] = LatencyEvaluator().run(_ctx(spans), {"budget_ms": 0})
    assert res.verdict == "FAIL"
    assert res.value == 100.0
    assert "0ms" in res.comment

    skewed = [
        {"span_id": "s1", "start_time": t0 + timedelta(seconds=2), "end_time": t0},
    ]
    [skew_res] = LatencyEvaluator().run(_ctx(skewed), {"budget_ms": 1000})
    assert skew_res.verdict == "PASS"
    assert skew_res.value == 0.0


def test_latency_falls_back_to_default_budget_when_unset_or_blank():
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    spans = [{"span_id": "s1", "start_time": t0, "end_time": t0 + timedelta(milliseconds=50)}]
    for params in ({}, {"budget_ms": None}, {"budget_ms": ""}):
        [res] = LatencyEvaluator().run(_ctx(spans), params)
        assert res.verdict == "PASS"
        assert res.value == 50.0


def test_tool_consistency_resolves_flat_tool_calls_without_function_wrapper():
    spans = [
        {
            "span_id": "g1",
            "type": GENERATION,
            "tool_call_names": ["get_weather"],
            "input": json.dumps([{"role": "user", "content": "Weather in NYC?"}]),
            "output": json.dumps(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_1", "name": "get_weather", "args": {"city": "NYC"}}
                        ],
                    }
                ]
            ),
        },
        {
            "span_id": "g2",
            "type": GENERATION,
            "tool_call_names": [],
            "input": json.dumps(
                [{"role": "tool", "tool_call_id": "call_1", "content": "72F sunny"}]
            ),
            "output": json.dumps([{"role": "assistant", "content": "It is 72F and sunny."}]),
        },
    ]
    [res] = ToolConsistencyEvaluator().run(_ctx(spans), {})
    assert res.verdict == "PASS"
    assert res.value == 1.0


def test_tool_consistency_handles_preparsed_envelopes_and_call_id():
    spans = [
        {
            "span_id": "g1",
            "type": GENERATION,
            "tool_call_names": ["lookup_order"],
            "input": [{"role": "user", "content": "Order 42?"}],
            "output": {
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [{"call_id": "c_42", "name": "lookup_order"}],
                    }
                ]
            },
        },
        {
            "span_id": "g2",
            "type": GENERATION,
            "tool_call_names": [],
            "input": [{"role": "tool", "call_id": "c_42", "content": "shipped"}],
            "output": {"role": "assistant", "content": "Shipped."},
        },
    ]
    [res] = ToolConsistencyEvaluator().run(_ctx(spans), {})
    assert res.verdict == "PASS"


def test_tool_consistency_resolves_anthropic_tool_use_and_tool_result_blocks():
    spans = [
        {
            "span_id": "g1",
            "type": GENERATION,
            "tool_call_names": ["search_docs"],
            "input": json.dumps([{"role": "user", "content": "Refund policy?"}]),
            "output": json.dumps(
                [
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "search_docs",
                                "input": {"query": "refund"},
                            }
                        ],
                    }
                ]
            ),
        },
        {
            "span_id": "g2",
            "type": GENERATION,
            "tool_call_names": [],
            "input": json.dumps(
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": "30-day window",
                            }
                        ],
                    }
                ]
            ),
            "output": json.dumps([{"role": "assistant", "content": "30-day refund window."}]),
        },
    ]
    [res] = ToolConsistencyEvaluator().run(_ctx(spans), {})
    assert res.verdict == "PASS"


def test_tool_consistency_still_flags_unexecuted_requested_tool():
    spans = [
        {
            "span_id": "g1",
            "type": GENERATION,
            "tool_call_names": ["get_weather"],
            "output": json.dumps(
                [
                    {
                        "role": "assistant",
                        "tool_calls": [{"id": "call_1", "name": "get_weather"}],
                    }
                ]
            ),
        },
    ]
    [res] = ToolConsistencyEvaluator().run(_ctx(spans), {})
    assert res.verdict == "FAIL"
    assert res.comment == "requested but not executed: get_weather"


def test_required_tools_counts_generation_message_executions_and_dedupes():
    spans = [
        {
            "span_id": "g1",
            "type": GENERATION,
            "output": [
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "c1", "function": {"name": "get_weather"}}],
                }
            ],
        },
        {
            "span_id": "g2",
            "type": GENERATION,
            "input": [{"role": "tool", "tool_call_id": "c1", "content": "sunny"}],
        },
    ]
    [ok_res] = RequiredToolsEvaluator().run(_ctx(spans), {"tools": ["get_weather", "get_weather"]})
    assert ok_res.verdict == "PASS"

    [fail_res] = RequiredToolsEvaluator().run(
        _ctx(spans), {"tools": ["get_weather", "send_email", "send_email"]}
    )
    assert fail_res.verdict == "FAIL"
    assert fail_res.comment == "missing required tools: send_email"


def test_run_outcome_and_tool_success_evaluators():
    spans = [
        {"span_id": "t1", "type": TOOL, "name": "lookup", "level": "DEFAULT"},
        {
            "span_id": "t2",
            "type": TOOL,
            "name": "charge",
            "level": "ERROR",
            "status_message": "card declined",
        },
    ]
    [outcome] = RunOutcomeEvaluator().run(_ctx(spans), {})
    assert outcome.verdict == "FAIL"
    assert outcome.comment == "errors: charge"

    tool_results = ToolSuccessEvaluator().run(_ctx(spans), {})
    assert [(r.target_span_id, r.verdict, r.comment) for r in tool_results] == [
        ("t1", "PASS", ""),
        ("t2", "FAIL", "card declined"),
    ]
