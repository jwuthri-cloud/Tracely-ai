"""Regression tests for pure trace helpers (`domain/traces/spans.py` & `metadata.py`)."""

from __future__ import annotations

import json

import pytest

from tracely.domain.traces.metadata import parse_thread_meta
from tracely.domain.traces.spans import failure_facts, root_span, system_prompt


def test_root_span_recognizes_none_parent_span_id():
    child = {"span_id": "c1", "parent_span_id": "r1", "type": "TOOL", "name": "lookup"}
    root = {"span_id": "r1", "parent_span_id": None, "type": "AGENT", "name": "planner"}
    assert root_span([child, root]) is root


def test_system_prompt_handles_preparsed_lists_and_message_envelopes():
    preparsed = [
        {
            "input": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "hi"},
            ]
        }
    ]
    assert system_prompt(preparsed) == "Be concise."

    wrapped_json = [
        {
            "input": json.dumps(
                {
                    "messages": [
                        {"role": "system", "content": "Follow policy."},
                        {"role": "user", "content": "refund"},
                    ]
                }
            )
        }
    ]
    assert system_prompt(wrapped_json) == "Follow policy."

    single_msg = [{"input": json.dumps({"role": "system", "content": "Solo system."})}]
    assert system_prompt(single_msg) == "Solo system."


def test_failure_facts_prefers_root_input_over_earlier_child_and_handles_empty():
    child_tool = {
        "span_id": "t1",
        "parent_span_id": "r1",
        "type": "TOOL",
        "name": "search",
        "input": '{"q": "internal"}',
        "output": '{"hits": []}',
        "level": "DEFAULT",
    }
    root = {
        "span_id": "r1",
        "parent_span_id": "",
        "type": "AGENT",
        "name": "assistant",
        "input": "What is my balance?",
        "output": "Sorry, failed.",
        "level": "ERROR",
        "status_message": "boom",
        "tool_call_names": ["search", "ledger"],
    }
    facts = failure_facts([child_tool, root])
    assert facts.user_input == "What is my balance?"
    assert facts.agent_answer == "Sorry, failed."
    assert facts.missing_tools == ["ledger"]

    empty = failure_facts([])
    assert empty.user_input == ""
    assert empty.agent_answer == ""
    assert empty.missing_tools == []


@pytest.mark.parametrize("raw", ["null", "[]", "123", '"hello"', "true", "not-json"])
def test_parse_thread_meta_ignores_non_object_json(raw):
    assert parse_thread_meta(raw) == {}


def test_parse_thread_meta_strips_prefix():
    raw = json.dumps({"tracely.metadata.tenant": "acme", "region": "us"})
    assert parse_thread_meta(raw) == {"tenant": "acme", "region": "us"}
