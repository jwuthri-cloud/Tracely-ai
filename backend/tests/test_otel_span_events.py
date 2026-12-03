"""Regression tests for OTel GenAI span events and whitespace-prefixed fallback IO payloads."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import Span

from tracely.otel.io_field import _io_field
from tracely.otel.span_events import events_io, first_token_time


def _kv(key: str, value: object) -> KeyValue:
    if isinstance(value, bool):
        return KeyValue(key=key, value=AnyValue(bool_value=value))
    if isinstance(value, int):
        return KeyValue(key=key, value=AnyValue(int_value=value))
    return KeyValue(key=key, value=AnyValue(string_value=str(value)))


def _span_with_events(events: list[tuple[str, dict[str, object], int]]) -> Span:
    span = Span(trace_id=b"\x01" * 16, span_id=b"\x02" * 8, name="chat")
    for name, attrs, ts_ns in events:
        span.events.append(
            Span.Event(
                name=name,
                time_unix_nano=ts_ns,
                attributes=[_kv(k, v) for k, v in attrs.items()],
            )
        )
    return span


def test_events_io_does_not_overwrite_fallback_role_with_empty_or_null():
    span = _span_with_events([
        ("gen_ai.user.message", {"body": json.dumps({"role": None, "content": "hi"})}, 1),
        ("gen_ai.tool.message", {"body": json.dumps({"role": "", "content": "ok"})}, 2),
        (
            "gen_ai.choice",
            {"message": json.dumps({"role": None, "content": "hello"})},
            3,
        ),
        (
            "gen_ai.choice",
            {"message": json.dumps({"role": "", "content": "world"})},
            4,
        ),
    ])
    inputs, outputs = events_io(span)
    assert inputs == [
        {"role": "user", "content": "hi"},
        {"role": "tool", "content": "ok"},
    ]
    assert outputs == [
        {"role": "assistant", "content": "hello"},
        {"role": "assistant", "content": "world"},
    ]


def test_events_io_keeps_tool_call_only_assistant_event_and_null_message_wrapper():
    tool_calls = [{"id": "call_1", "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'}}]
    span = _span_with_events([
        ("gen_ai.assistant.message", {"tool_calls": json.dumps(tool_calls)}, 1),
        (
            "gen_ai.choice",
            {"body": json.dumps({"message": None, "content": "fallback reply"})},
            2,
        ),
    ])
    inputs, outputs = events_io(span)
    assert inputs == [{"role": "assistant", "tool_calls": tool_calls}]
    assert outputs == [{"role": "assistant", "message": None, "content": "fallback reply"}]


def test_first_token_time_skips_zero_timestamp_event():
    span = _span_with_events([
        ("First Token Stream Event", {}, 0),
        ("First Token Stream Event", {}, 2_500_000_000),
    ])
    assert first_token_time(span) == datetime.fromtimestamp(2.5, tz=timezone.utc)


def test_io_field_fallback_normalizes_whitespace_prefixed_json_and_python_repr():
    # Whitespace-prefixed empty message list should be dropped just like unpadded input.value
    empty_msgs = '\n  [{"role": "user", "content": ""}]'
    assert _io_field({"input.value": empty_msgs}, "input") is None

    # Whitespace-prefixed Python repr dict should be normalized to valid JSON
    py_repr = "  {'status': 'ok', 'count': 3}\n"
    normalized = _io_field({"output.value": py_repr}, "output")
    assert normalized is not None
    assert json.loads(normalized) == {"status": "ok", "count": 3}
