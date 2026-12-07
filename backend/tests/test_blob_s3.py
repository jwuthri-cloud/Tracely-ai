"""The blob client: blank settings fall back to AWS's default credential chain, and raw OTLP
bodies are tagged so a bucket lifecycle rule can expire them without touching fixtures/cases."""

from __future__ import annotations

import pytest

from tracely.config import settings
from tracely.infrastructure.blob import s3


@pytest.fixture(autouse=True)
def _fresh_client(monkeypatch):
    monkeypatch.setattr(s3, "_client", None)


def _captured_client_kwargs(monkeypatch) -> dict:
    seen: dict = {}

    def fake_client(service, **kwargs):
        seen.update(kwargs, service=service)
        return object()

    monkeypatch.setattr(s3.boto3, "client", fake_client)
    s3._s3()
    return seen


def test_static_keys_and_endpoint_are_passed_through(monkeypatch):
    monkeypatch.setattr(settings, "s3_endpoint_url", "http://minio:9000")
    monkeypatch.setattr(settings, "s3_access_key_id", "tracely")
    monkeypatch.setattr(settings, "s3_secret_access_key", "tracely-secret")
    kw = _captured_client_kwargs(monkeypatch)
    assert kw["endpoint_url"] == "http://minio:9000"
    assert kw["aws_access_key_id"] == "tracely"
    assert kw["aws_secret_access_key"] == "tracely-secret"


def test_blank_settings_use_the_default_credential_chain(monkeypatch):
    monkeypatch.setattr(settings, "s3_endpoint_url", "")
    monkeypatch.setattr(settings, "s3_access_key_id", "")
    monkeypatch.setattr(settings, "s3_secret_access_key", "")
    kw = _captured_client_kwargs(monkeypatch)
    assert kw["endpoint_url"] is None
    assert kw["aws_access_key_id"] is None
    assert kw["aws_secret_access_key"] is None


class _Recorder:
    def __init__(self):
        self.calls: list[dict] = []

    def put_object(self, **kwargs):
        self.calls.append(kwargs)


@pytest.mark.parametrize(
    ("key", "tagged"),
    [
        (s3.event_blob_key("p1", "b1", "application/x-protobuf"), True),
        (s3.event_blob_key("p1", "b1", "application/json"), True),
        (s3.assistant_blob_key("p1", "a1"), False),
        (f"{settings.s3_event_prefix}fixtures/p1/case.json", False),
        (f"{settings.s3_event_prefix}cases/p1/case.json", False),
        (f"{settings.s3_event_prefix}fixtures/otlp/x.json", False),
        ("other/p1/otlp/b1.json", False),
    ],
)
def test_only_raw_otlp_bodies_carry_the_expiry_tag(monkeypatch, key, tagged):
    rec = _Recorder()
    monkeypatch.setattr(s3, "_s3", lambda: rec)
    s3.put_blob(key, b"{}", "application/json")
    (call,) = rec.calls
    assert call["Key"] == key
    assert (call.get("Tagging") == s3.OTLP_TAG) is tagged
    assert tagged or "Tagging" not in call
