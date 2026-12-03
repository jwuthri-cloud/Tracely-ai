"""Regression tests for CLI polling deadlines, URL encoding, and HTTP error handling."""

from __future__ import annotations

import argparse
import io
import time
import urllib.error

from tracely_sdk import cli


def _simulate_args(**over):
    base = dict(
        agent="planner",
        agents=None,
        all_agents=False,
        env="ci",
        api="http://api.test",
        key="k",
        web_url="",
        pr=None,
        sha="deadbeef",
        github=False,
        no_github=True,
        token="",
        dry_run=True,
        min_pass_rate=None,
        max_score_drop=None,
        timeout=30,
    )
    base.update(over)
    return argparse.Namespace(**base)


def _replay_args(**over):
    base = dict(
        api="http://api.test",
        key="k",
        web_url="",
        agent="planner",
        entrypoint="fake_mod:run",
        cmd=None,
        live=False,
        lenient=False,
        env="ci",
        sha="deadbeef",
        pr=None,
        github=False,
        no_github=True,
        token="",
        dry_run=True,
        run_id="run-1",
    )
    base.update(over)
    return argparse.Namespace(**base)


def test_poll_gate_checks_once_when_remaining_timeout_is_zero(monkeypatch):
    """When agent 1 consumes the shared budget, an already-finished agent 2 must still be read."""
    calls = []

    def fake_get(url, key):
        calls.append(url)
        return {"id": "g2", "status": "PASS", "finished_at": "2026-12-01T00:00:00Z"}

    monkeypatch.setattr(cli, "_get_json", fake_get)
    result = cli.poll_gate("http://api.test", "k", "g2", timeout=0, quiet=True)
    assert result["id"] == "g2"
    assert len(calls) == 1


def test_poll_gate_caps_sleep_to_remaining_budget(monkeypatch):
    """Polling must not sleep a full 5s when less than 5s remain before the deadline."""
    now = [100.0]
    sleeps: list[float] = []

    def fake_time():
        return now[0]

    def fake_sleep(seconds: float):
        sleeps.append(seconds)
        now[0] += seconds

    responses = iter(
        [
            {"id": "g1", "finished_at": None},
            {"id": "g1", "finished_at": "2026-12-01T00:00:01Z"},
        ]
    )
    monkeypatch.setattr(time, "time", fake_time)
    monkeypatch.setattr(time, "sleep", fake_sleep)
    monkeypatch.setattr(cli, "_get_json", lambda url, key: next(responses))

    result = cli.poll_gate("http://api.test", "k", "g1", timeout=1.5, quiet=True)
    assert result["finished_at"]
    assert sleeps == [1.5]


def test_cmd_simulate_does_not_truncate_subsecond_remaining_budget(monkeypatch):
    """Remaining budget between agents is passed as float, not int-truncated to 0."""
    now = [100.0]
    seen_timeouts: list[float] = []

    def fake_time():
        return now[0]

    def fake_poll(api, key, gid, timeout, quiet=False):
        seen_timeouts.append(timeout)
        now[0] += 9.4  # leaves 0.6s for the second agent
        return {
            "id": gid,
            "agent": gid,
            "env": "ci",
            "status": "PASS",
            "passed": 1,
            "failed": 0,
            "skipped": 0,
            "total": 1,
            "cases": [],
        }

    monkeypatch.setattr(time, "time", fake_time)
    monkeypatch.setattr(
        cli, "start_simulation", lambda api, key, agent, *a, **k: {"id": f"g-{agent}"}
    )
    monkeypatch.setattr(cli, "poll_gate", fake_poll)
    monkeypatch.setattr(cli, "gh_context", lambda: ("", "", None))

    code = cli.cmd_simulate(_simulate_args(agent=None, agents=["a", "b"], timeout=10))
    assert code == 0
    assert seen_timeouts[0] == 10.0
    assert 0.5 < seen_timeouts[1] < 0.7


def test_replay_and_wait_helpers_url_encode_parameters(monkeypatch):
    """Agent slugs, run IDs, and trace IDs with reserved URL chars must be encoded."""
    seen_urls: list[str] = []

    def fake_get(url, key):
        seen_urls.append(url)
        if "/api/gate/suite?" in url:
            return {"cases": []}
        if "/api/gate/run-traces?" in url:
            return {"trace_ids": ["t1"]}
        if "/api/traces/" in url:
            return {"spans": [{"id": "s1"}]}
        raise AssertionError(url)

    monkeypatch.setattr(cli, "_get_json", fake_get)

    assert cli.cmd_replay(_replay_args(agent="sales & ops#1")) == 0
    assert "agent=sales+%26+ops%231" in seen_urls[0]

    assert cli._wait_for_run_traces("http://api.test", "k", "a&b", "run#1&x=2", 1, 5) == 1
    assert "agent=a%26b&run_id=run%231%26x%3D2" in seen_urls[1]

    assert cli._wait_for_traces("http://api.test", "k", ["trace/1#frag"], timeout=5) is True
    assert seen_urls[2].endswith("/api/traces/trace%2F1%23frag")


def test_cmd_replay_handles_url_error_on_suite_fetch(monkeypatch, capsys):
    def boom(url, key):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(cli, "_get_json", boom)
    code = cli.cmd_replay(_replay_args())
    assert code == 2
    assert "cannot reach Tracely" in capsys.readouterr().out


def test_cmd_replay_handles_http_and_url_errors_on_trigger_gate(monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "_get_json",
        lambda url, key: {
            "cases": [{"id": "c1", "title": "t", "input": "hi", "fixtures": None}]
        },
    )
    monkeypatch.setattr(cli, "_wait_for_run_traces", lambda *a, **k: 0)
    monkeypatch.setattr(cli, "gh_context", lambda: ("", "", None))

    def unauthorized(*a, **k):
        raise urllib.error.HTTPError(
            "http://api.test/api/gate", 401, "Unauthorized", {}, io.BytesIO(b"invalid key")
        )

    monkeypatch.setattr(cli, "trigger_gate", unauthorized)
    code = cli.cmd_replay(
        _replay_args(entrypoint=None, cmd="true", key=cli.DEV_KEY, cmd_timeout=5)
    )
    assert code == 2
    out = capsys.readouterr().out
    assert "401" in out and "TRACELY_KEY is unset" in out

    def unreachable(*a, **k):
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(cli, "trigger_gate", unreachable)
    code = cli.cmd_replay(_replay_args(entrypoint=None, cmd="true", cmd_timeout=5))
    assert code == 2
    assert "cannot reach Tracely" in capsys.readouterr().out


def test_cmd_export_handles_http_and_url_errors_on_stderr(monkeypatch, capsys):
    args = argparse.Namespace(
        api="http://api.test",
        key=cli.DEV_KEY,
        web_url=None,
        agent=None,
        out=None,
        limit=0,
        from_ts=None,
        to_ts=None,
        evals=False,
        meta=None,
    )

    def unauthorized(*a, **k):
        raise urllib.error.HTTPError(
            "http://api.test/api/export", 401, "Unauthorized", {}, io.BytesIO(b"bad key")
        )

    monkeypatch.setattr(cli, "download_export", unauthorized)
    assert cli.cmd_export(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "401" in captured.err and "TRACELY_KEY is unset" in captured.err

    def unreachable(*a, **k):
        raise urllib.error.URLError("dns failure")

    monkeypatch.setattr(cli, "download_export", unreachable)
    assert cli.cmd_export(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "cannot reach Tracely" in captured.err


def test_github_call_handles_empty_chunked_response(monkeypatch):
    class _EmptyChunkedResp(io.BytesIO):
        length = None

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(cli.urllib.request, "urlopen", lambda req, **kw: _EmptyChunkedResp(b""))
    assert cli.GitHub("tok")._call("DELETE", "/repos/o/r/issues/comments/1") == {}
