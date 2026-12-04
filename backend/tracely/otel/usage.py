"""Token usage + model parameter extraction.

`_usage` returns an additive token map; `usage_details` is summed leaf-wise downstream
(`arraySum(mapValues(usage_details))` in reads/gate), so it must hold only *non-overlapping*
counts (`input` + `output`). `total` is stored only as a fallback when neither component is
present (else it would double-count). Reasoning/cache breakdowns are subsets of input/output
(and provider-dependent — §13), so they stay out of this map and ride along in `metadata`.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any

from tracely.otel.attributes import _first, _ns_to_dt
from tracely.otel.messages import _as_obj, _parse_litellm_attr
from tracely.otel.types import EMBEDDING, GENERATION


def _parse_nonneg_int(v: Any) -> int | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if v >= 0 else None
    if isinstance(v, float):
        if not math.isfinite(v) or v < 0:
            return None
        return int(v)
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        try:
            n = int(s)
        except ValueError:
            return None
        return n if n >= 0 else None
    return None


def _first_token_count(attrs: dict[str, Any], keys: list[str]) -> int | None:
    for k in keys:
        if k in attrs:
            n = _parse_nonneg_int(attrs[k])
            if n is not None:
                return n
    return None


def _is_json_scalar(v: Any) -> bool:
    if isinstance(v, float):
        return math.isfinite(v)
    return isinstance(v, (str, int, bool))


def _usage(attrs: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    # When the user explicitly set the span's observation type to something non-LLM (AGENT, CHAIN,
    # THINKING, TOOL, etc.), skip auto-extracting `gen_ai.*`/`llm.*` token counts. Callbacks like
    # LiteLLM's `otel` dump completion attrs onto the CURRENT span — if that's an enclosing AGENT
    # wrapper, we'd double-count tokens (parent + each GENERATION child).
    explicit = _first(attrs, ["tracely.observation.type", "langfuse.observation.type"])
    if explicit and str(explicit).upper() not in {GENERATION, EMBEDDING}:
        return out
    # LiteLLM's `otel` callback packs the usage dict as a Python-repr string (or parsed dict) under
    # `llm.openai.usage` (e.g. "{'prompt_tokens':274,'completion_tokens':66,'total_tokens':340,...}").
    # Lift those fields into the attrs map first so the lookups below pick them up like flat keys.
    raw_usage = attrs.get("llm.openai.usage")
    parsed_usage: Any = None
    if isinstance(raw_usage, dict):
        parsed_usage = raw_usage
    elif raw_usage and isinstance(raw_usage, str):
        # `_parse_litellm_attr`, not a quote-swap + json.loads: the repr routinely contains
        # Python literals (`'completion_tokens_details': None`) that are not valid JSON, and the
        # naive parse raised on them — silently dropping every token count for the span.
        parsed_usage = _parse_litellm_attr(raw_usage)
    if isinstance(parsed_usage, dict):
        attrs = {**attrs}
        for k, v in parsed_usage.items():
            key = f"llm.openai.usage.{k}"
            if attrs.get(key) in (None, ""):
                attrs[key] = v
    inp = _first_token_count(attrs, [
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.prompt_tokens",
        "llm.token_count.prompt",
        "llm.openai.usage.prompt_tokens",
        "llm.openai.usage.input_tokens",
        # Vercel AI SDK (v4 `promptTokens` / v5 `inputTokens`)
        "ai.usage.promptTokens",
        "ai.usage.inputTokens",
    ])
    outp = _first_token_count(attrs, [
        "gen_ai.usage.output_tokens",
        "gen_ai.usage.completion_tokens",
        "llm.token_count.completion",
        "llm.openai.usage.completion_tokens",
        "llm.openai.usage.output_tokens",
        "ai.usage.completionTokens",
        "ai.usage.outputTokens",
    ])
    total = _first_token_count(attrs, [
        "gen_ai.usage.total_tokens",
        "llm.token_count.total",
        "llm.openai.usage.total_tokens",
        "ai.usage.totalTokens",
    ])
    if inp is not None:
        out["input"] = inp
    if outp is not None:
        out["output"] = outp
    if total is not None and "input" not in out and "output" not in out:
        out["total"] = total
    return out


def _invocation_model(attrs: dict[str, Any]) -> str:
    """The model out of OpenInference's `llm.invocation_parameters` blob.

    Some instrumentor code paths (the OpenAI one, on a plain `ChatCompletion`) emit no
    `llm.model_name` at all and put the model only in here — leaving `model_id` empty, which
    costs the Model column and every cost calculation that keys off it.
    """
    inv = _as_obj(attrs.get("llm.invocation_parameters"))
    if isinstance(inv, dict):
        model = inv.get("model")
        if isinstance(model, str) and model.strip():
            return model.strip()
    return ""


def _model_parameters(attrs: dict[str, Any]) -> str:
    """Sampling params as JSON. Merges OTel `gen_ai.request.*` with OpenInference's single-blob
    `llm.invocation_parameters` (JSON); scalar values only, to avoid dumping nested messages."""
    params: dict[str, Any] = {}
    for k in (
        "gen_ai.request.temperature",
        "gen_ai.request.max_tokens",
        "gen_ai.request.top_p",
        "gen_ai.request.frequency_penalty",
        "gen_ai.request.presence_penalty",
        "gen_ai.request.seed",
    ):
        if k in attrs and _is_json_scalar(attrs[k]):
            params[k.rsplit(".", 1)[-1]] = attrs[k]
    inv = _as_obj(attrs.get("llm.invocation_parameters"))
    if isinstance(inv, dict):
        for k, v in inv.items():
            if _is_json_scalar(v):
                params.setdefault(str(k), v)
    return json.dumps(params, allow_nan=False) if params else ""


def _completion_start(attrs: dict[str, Any]) -> datetime | None:
    """Time-to-first-token marker (R2/§8) — `tracely.completion_start_time` as epoch nanoseconds,
    if an instrumentor / the SDK emitted it. Best-effort; absent for most spans."""
    v = _first(attrs, ["tracely.completion_start_time"])
    ns = _parse_nonneg_int(v)
    if not ns:
        return None
    try:
        return _ns_to_dt(ns)
    except (TypeError, ValueError, OverflowError, OSError):
        return None
