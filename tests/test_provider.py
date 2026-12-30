import httpx
import pytest

from app.provider import ModelConfig, ModelFallbackError, ModelFallbackProvider


def make_provider():
    return ModelFallbackProvider(
        primary=ModelConfig("gemini-helium", "https://primary.test/v1", "primary-key", 1),
        secondary=ModelConfig("gemini-4-hydrogen", "https://secondary.test/v1", "secondary-key", 1),
    )


def test_timeout_on_primary_automatically_uses_secondary(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise httpx.TimeoutException("primary timed out")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Grounded response [F05]"}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr("app.provider.httpx.post", fake_post)
    provider = make_provider()

    result = provider.complete([{"role": "user", "content": "test"}])

    assert result == "Grounded response [F05]"
    assert calls == [
        "https://primary.test/v1/chat/completions",
        "https://secondary.test/v1/chat/completions",
    ]
    assert provider.last_used_model == "gemini-4-hydrogen"
    assert provider.fallback_used is True


def test_primary_success_does_not_call_secondary(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append(url)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Primary response"}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr("app.provider.httpx.post", fake_post)
    provider = make_provider()

    assert provider.complete([{"role": "user", "content": "test"}]) == "Primary response"
    assert calls == ["https://primary.test/v1/chat/completions"]
    assert provider.last_used_model == "gemini-helium"
    assert provider.fallback_used is False


def test_both_model_failures_raise_clear_error(monkeypatch):
    def fake_post(url, **kwargs):
        raise httpx.TimeoutException("request timed out")

    monkeypatch.setattr("app.provider.httpx.post", fake_post)

    with pytest.raises(ModelFallbackError, match="Both model attempts failed"):
        make_provider().complete([{"role": "user", "content": "test"}])


def test_http_error_includes_safe_provider_message(monkeypatch):
    def fake_post(url, **kwargs):
        return httpx.Response(
            400,
            json={"error": {"message": "API key is not valid"}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr("app.provider.httpx.post", fake_post)
    provider = make_provider()

    with pytest.raises(ModelFallbackError, match="HTTP 400 \\(API key is not valid\\)"):
        provider.complete([{"role": "user", "content": "test"}])


def test_unexpected_success_response_reports_shape(monkeypatch):
    def fake_post(url, **kwargs):
        return httpx.Response(
            200,
            json={"candidates": []},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr("app.provider.httpx.post", fake_post)
    provider = make_provider()

    with pytest.raises(ModelFallbackError, match="unexpected response format.*candidates"):
        provider.complete([{"role": "user", "content": "test"}])


class FakeStreamingResponse:
    def __init__(self, lines, error=None):
        self.lines = lines
        self.error = error
        self.is_error = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def iter_lines(self):
        yield from self.lines
        if self.error:
            raise self.error


def sse_chunk(text):
    import json

    return f'data: {json.dumps({"choices": [{"delta": {"content": text}}]})}'


def test_streaming_resets_partial_primary_before_secondary_fallback(monkeypatch):
    responses = iter([
        FakeStreamingResponse([sse_chunk("partial primary")], httpx.ReadTimeout("timed out")),
        FakeStreamingResponse([sse_chunk("complete secondary"), "data: [DONE]"]),
    ])
    monkeypatch.setattr("app.provider.httpx.stream", lambda *args, **kwargs: next(responses))
    provider = make_provider()
    events = []

    result = provider.complete_stream(
        [{"role": "user", "content": "test"}],
        lambda chunk: events.append(("chunk", chunk)),
        lambda: events.append(("reset", "")),
    )

    assert result == "complete secondary"
    assert events == [
        ("chunk", "partial primary"),
        ("reset", ""),
        ("chunk", "complete secondary"),
    ]
    assert provider.last_used_model == "gemini-4-hydrogen"
    assert provider.fallback_used is True


def test_streaming_primary_success_returns_incremental_chunks(monkeypatch):
    response = FakeStreamingResponse([
        sse_chunk("First "),
        sse_chunk("answer [F05]"),
        "data: [DONE]",
    ])
    monkeypatch.setattr("app.provider.httpx.stream", lambda *args, **kwargs: response)
    provider = make_provider()
    chunks = []
    resets = []

    result = provider.complete_stream(
        [{"role": "user", "content": "test"}],
        chunks.append,
        lambda: resets.append(True),
    )

    assert result == "First answer [F05]"
    assert chunks == ["First ", "answer [F05]"]
    assert resets == []
    assert provider.last_used_model == "gemini-helium"
    assert provider.fallback_used is False
