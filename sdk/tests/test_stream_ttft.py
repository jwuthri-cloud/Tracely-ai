"""Streaming calls must record a span, and mark where thinking ends and answering begins.

Before this, a streamed call closed its span the moment `create()` returned — before a single token
existed — so it captured the request and nothing else, and `tracely.completion_start_time` (the
column, the mapper and the ops-metric all already exist) was never written by anything.

The mark is the answer to "thinking and generation show the same 3.4s": for a reasoning model the
first CONTENT delta is exactly the boundary between the two.
"""

from __future__ import annotations

import types

from tracely_sdk._wrap import anthropic_delta, openai_delta, wrap_method


def _chunk(content=None, reasoning=None, reasoning_content=None):
    delta = types.SimpleNamespace(content=content)
    if reasoning is not None:
        delta.reasoning = reasoning
    if reasoning_content is not None:
        delta.reasoning_content = reasoning_content
    return types.SimpleNamespace(choices=[types.SimpleNamespace(delta=delta)])


class FakeSpan:
    def __init__(self):
        self.attrs: dict = {}
        self.ended = False

    def set_attribute(self, k, v):
        self.attrs[k] = v

    def end(self):
        self.ended = True


class Resource:
    """A stand-in provider client whose `create` returns a chunk iterator when stream=True."""

    def __init__(self, chunks):
        self._chunks = chunks

    def create(self, **kwargs):
        return iter(self._chunks)


def _wrapped(chunks, monkeypatch, **kw):
    """Wrap `Resource.create`, with the SDK's `llm()` span swapped for a fake we can inspect."""
    import contextlib

    from tracely_sdk import _wrap

    span = FakeSpan()

    @contextlib.contextmanager
    def fake_llm(_model):
        yield span

    monkeypatch.setattr(_wrap, "llm", fake_llm)
    monkeypatch.setattr(_wrap, "set_io", lambda s, **kwargs: s.attrs.update(kwargs))
    r = Resource(chunks)
    wrap_method(r, "create", lambda s, resp: None, **kw)
    return r, span


# ── delta shapes ─────────────────────────────────────────────────────────────

def test_openai_delta_distinguishes_content_from_reasoning():
    assert openai_delta(_chunk(content="hi")) == ("content", "hi")
    assert openai_delta(_chunk(reasoning="hmm")) == ("reasoning", "hmm")
    assert openai_delta(_chunk(reasoning_content="hmm")) == ("reasoning", "hmm")
    assert openai_delta(_chunk()) == ("", "")
    assert openai_delta(types.SimpleNamespace(choices=[])) == ("", "")  # usage-only final chunk


def test_anthropic_delta_reads_thinking_and_text():
    def ev(dtype, **kw):
        return types.SimpleNamespace(
            type="content_block_delta", delta=types.SimpleNamespace(type=dtype, **kw)
        )

    assert anthropic_delta(ev("text_delta", text="hi")) == ("content", "hi")
    assert anthropic_delta(ev("thinking_delta", thinking="hmm")) == ("reasoning", "hmm")
    assert anthropic_delta(ev("text_delta", text="")) == ("", "")
    assert anthropic_delta(ev("thinking_delta", thinking="")) == ("", "")
    assert anthropic_delta(types.SimpleNamespace(type="message_start")) == ("", "")


# ── the span ─────────────────────────────────────────────────────────────────

def test_ttft_is_stamped_at_the_first_content_delta(monkeypatch):
    """Reasoning first, then the answer — the mark lands on the ANSWER, not on the thinking."""
    chunks = [_chunk(reasoning="think"), _chunk(reasoning="ing"), _chunk(content="Hel"), _chunk(content="lo")]
    r, span = _wrapped(chunks, monkeypatch)

    stream = r.create(model="m", stream=True)
    assert "tracely.completion_start_time" not in span.attrs  # nothing consumed yet
    out = list(stream)

    assert len(out) == 4  # every chunk still reaches the caller
    mark = span.attrs["tracely.completion_start_time"]
    assert isinstance(mark, int) and mark > 1_000_000_000_000_000_000  # epoch NANOseconds


def test_stream_records_content_and_reasoning_separately(monkeypatch):
    chunks = [_chunk(reasoning="because "), _chunk(reasoning="reasons"), _chunk(content="42")]
    r, span = _wrapped(chunks, monkeypatch)
    list(r.create(model="m", stream=True))
    assert span.attrs["output"] == {"role": "assistant", "content": "42", "reasoning": "because reasons"}


def test_span_stays_open_until_the_stream_is_consumed(monkeypatch):
    r, span = _wrapped([_chunk(content="a")], monkeypatch)
    stream = r.create(model="m", stream=True)
    assert "output" not in span.attrs  # would have been the old behaviour: closed, empty
    list(stream)
    assert span.attrs["output"]["content"] == "a"


def test_a_stream_with_no_content_still_closes(monkeypatch):
    """A call that only ever reasons (or is cut off) must not leave the span open — an unended
    span is never exported, so the call would vanish from the trace."""
    r, span = _wrapped([_chunk(reasoning="...")], monkeypatch)
    list(r.create(model="m", stream=True))
    assert "tracely.completion_start_time" not in span.attrs
    assert span.attrs["output"] == {"role": "assistant", "content": "", "reasoning": "..."}


def test_abandoned_stream_is_closed_by_close(monkeypatch):
    r, span = _wrapped([_chunk(content="a"), _chunk(content="b")], monkeypatch)
    stream = r.create(model="m", stream=True)
    next(iter(stream))
    stream.close()
    assert span.attrs["output"]["content"] == "a"


def test_non_streaming_calls_are_unchanged(monkeypatch):
    captured = {}
    import contextlib

    from tracely_sdk import _wrap

    span = FakeSpan()

    @contextlib.contextmanager
    def fake_llm(_m):
        yield span

    monkeypatch.setattr(_wrap, "llm", fake_llm)
    monkeypatch.setattr(_wrap, "set_io", lambda s, **kw: None)

    class R:
        def create(self, **kwargs):
            return {"ok": True}

    r = R()
    wrap_method(r, "create", lambda s, resp: captured.update(resp))
    assert r.create(model="m") == {"ok": True}
    assert captured == {"ok": True}  # capture() still runs for non-streaming


def test_empty_anthropic_text_delta_does_not_stamp_ttft(monkeypatch):
    def ev(dtype, **kw):
        return types.SimpleNamespace(
            type="content_block_delta", delta=types.SimpleNamespace(type=dtype, **kw)
        )

    chunks = [
        ev("text_delta", text=""),
        ev("thinking_delta", thinking="plan"),
        ev("text_delta", text="ok"),
    ]
    r, span = _wrapped(chunks, monkeypatch, stream_delta=anthropic_delta)
    stream = r.create(model="m", stream=True)
    it = iter(stream)
    next(it)  # empty text_delta must NOT stamp TTFT
    assert "tracely.completion_start_time" not in span.attrs
    next(it)  # thinking_delta must NOT stamp TTFT
    assert "tracely.completion_start_time" not in span.attrs
    next(it)  # first non-empty text_delta stamps TTFT
    assert "tracely.completion_start_time" in span.attrs
    list(it)
    assert span.attrs["output"] == {"role": "assistant", "content": "ok", "reasoning": "plan"}


def test_iterable_non_iterator_stream_and_context_manager_return(monkeypatch):
    """Providers may return an iterable (implementing __iter__ without __next__) or a context
    manager whose __enter__ returns the underlying stream."""
    import contextlib

    from tracely_sdk import _wrap

    span = FakeSpan()
    exited = {"cm": False}

    @contextlib.contextmanager
    def fake_llm(_m):
        try:
            yield span
        finally:
            span.end()

    monkeypatch.setattr(_wrap, "llm", fake_llm)
    monkeypatch.setattr(_wrap, "set_io", lambda s, **kw: s.attrs.update(kw))

    class IterableStream:
        def __init__(self, items):
            self._items = items

        def __iter__(self):
            return iter(self._items)

    class StreamManager:
        def __init__(self, items):
            self._items = items

        def __enter__(self):
            return IterableStream(self._items)

        def __exit__(self, *exc):
            exited["cm"] = True

    class R:
        def create(self, **kwargs):
            return StreamManager([_chunk(content="hello "), _chunk(content="world")])

    r = R()
    wrap_method(r, "create", lambda s, resp: None)
    with r.create(model="m", stream=True) as stream:
        items = list(stream)

    assert len(items) == 2
    assert exited["cm"] is True
    assert span.ended is True
    assert span.attrs["output"] == {"role": "assistant", "content": "hello world"}


def test_async_iterable_stream_and_aclose(monkeypatch):
    import asyncio
    import contextlib

    from tracely_sdk import _wrap

    span = FakeSpan()
    closed = {"inner": False}

    @contextlib.contextmanager
    def fake_llm(_m):
        try:
            yield span
        finally:
            span.end()

    monkeypatch.setattr(_wrap, "llm", fake_llm)
    monkeypatch.setattr(_wrap, "set_io", lambda s, **kw: s.attrs.update(kw))

    class AsyncIterableStream:
        def __init__(self, items):
            self._items = items

        def __aiter__(self):
            async def _gen():
                for item in self._items:
                    yield item

            return _gen()

        async def aclose(self):
            closed["inner"] = True

    class AsyncR:
        async def create(self, **kwargs):
            return AsyncIterableStream([_chunk(content="a"), _chunk(content="b")])

    async def _run():
        r = AsyncR()
        wrap_method(r, "create", lambda s, resp: None)
        stream = await r.create(model="m", stream=True)
        ait = stream.__aiter__()
        first = await ait.__anext__()
        assert first.choices[0].delta.content == "a"
        assert span.ended is False
        await stream.aclose()

    asyncio.run(_run())
    assert closed["inner"] is True
    assert span.ended is True
    assert span.attrs["output"] == {"role": "assistant", "content": "a"}
