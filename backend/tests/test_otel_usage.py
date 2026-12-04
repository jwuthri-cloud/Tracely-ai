"""Unit tests for OTLP token usage, model parameter, and TTFT extraction."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from tracely.otel.usage import _completion_start, _model_parameters, _usage


def test_usage_rejects_bool_negative_and_non_finite_without_crashing() -> None:
    assert _usage({
        "gen_ai.usage.input_tokens": float("inf"),
        "gen_ai.usage.output_tokens": float("-inf"),
        "gen_ai.usage.total_tokens": float("nan"),
    }) == {}

    assert _usage({
        "gen_ai.usage.input_tokens": True,
        "gen_ai.usage.output_tokens": False,
        "gen_ai.usage.total_tokens": True,
    }) == {}

    assert _usage({
        "gen_ai.usage.input_tokens": -10,
        "gen_ai.usage.output_tokens": "-5",
        "gen_ai.usage.total_tokens": -1,
    }) == {}

    # An invalid higher-priority attribute falls back to the next valid candidate key.
    assert _usage({
        "gen_ai.usage.input_tokens": True,
        "llm.token_count.prompt": 42,
        "gen_ai.usage.output_tokens": float("inf"),
        "llm.token_count.completion": "17",
    }) == {"input": 42, "output": 17}


def test_usage_lifts_preparsed_dict_and_responses_api_keys() -> None:
    assert _usage({
        "llm.openai.usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42},
    }) == {"input": 30, "output": 12}

    assert _usage({
        "llm.openai.usage": {"input_tokens": 45, "output_tokens": 15, "total_tokens": 60},
    }) == {"input": 45, "output": 15}

    # Explicit flat keys win over lifted dict keys.
    assert _usage({
        "llm.openai.usage.prompt_tokens": 99,
        "llm.openai.usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }) == {"input": 99, "output": 5}


def test_usage_supports_vercel_ai_sdk_total_tokens_fallback() -> None:
    assert _usage({"ai.usage.totalTokens": 321}) == {"total": 321}
    assert _usage({
        "ai.usage.inputTokens": 100,
        "ai.usage.totalTokens": 321,
    }) == {"input": 100}


def test_model_parameters_skips_none_non_scalars_and_non_finite_floats() -> None:
    raw = _model_parameters({
        "gen_ai.request.temperature": None,
        "gen_ai.request.max_tokens": {"nested": "bad"},
        "gen_ai.request.top_p": float("nan"),
        "gen_ai.request.frequency_penalty": float("inf"),
        "gen_ai.request.seed": 7,
        "llm.invocation_parameters": {
            "temperature": 0.4,
            "presence_penalty": float("-inf"),
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        },
    })
    assert "NaN" not in raw and "Infinity" not in raw
    assert json.loads(raw) == {
        "seed": 7,
        "temperature": 0.4,
        "stream": False,
    }

    # When every candidate value is filtered out, return "" instead of "{}".
    assert _model_parameters({
        "gen_ai.request.temperature": None,
        "gen_ai.request.top_p": float("inf"),
        "llm.invocation_parameters": {"top_p": float("nan"), "tools": []},
    }) == ""


def test_completion_start_rejects_bool_non_finite_negative_and_out_of_range() -> None:
    for bad in (True, False, 0, -1, float("inf"), float("-inf"), float("nan"), 10**25, "bad"):
        assert _completion_start({"tracely.completion_start_time": bad}) is None

    ts_ns = 1_700_000_000_500_000_000
    expected = datetime.fromtimestamp(ts_ns / 1e9, tz=timezone.utc)
    assert _completion_start({"tracely.completion_start_time": ts_ns}) == expected
    assert _completion_start({"tracely.completion_start_time": str(ts_ns)}) == expected
