import json
from dataclasses import dataclass
from typing import Callable

import httpx


def _http_error_detail(response: httpx.Response) -> str:
    detail = "request rejected"
    try:
        payload = response.json()
        errors = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            errors = payload[0].get("error")
        if isinstance(errors, dict):
            detail = _safe_error_detail(errors.get("message"))
    except ValueError:
        pass
    return f"HTTP {response.status_code} ({detail})"


def _safe_error_detail(value: object) -> str:
    if not isinstance(value, str):
        return "request rejected"
    return " ".join(value.split())[:180] or "request rejected"


@dataclass
class ModelConfig:
    name: str
    api_url: str
    api_key: str
    timeout_seconds: float


class ModelFallbackError(RuntimeError):
    pass


class ModelFallbackProvider:
    def __init__(self, primary: ModelConfig, secondary: ModelConfig):
        self.primary = primary
        self.secondary = secondary
        self.last_used_model: str | None = None
        self.fallback_used = False
        self.last_attempt_count = 0

    @property
    def is_configured(self) -> bool:
        return bool(self.primary.api_key or self.secondary.api_key)

    def complete(self, messages: list[dict]) -> str:
        failures: list[str] = []
        self.last_used_model = None
        self.fallback_used = False
        self.last_attempt_count = 0
        for label, config in (("primary", self.primary), ("secondary", self.secondary)):
            if not config.api_key:
                failures.append(f"{label}: not configured")
                continue
            self.last_attempt_count += 1
            try:
                response = httpx.post(
                    f"{config.api_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"},
                    json={"model": config.name, "messages": messages, "temperature": 0, "max_tokens": 300},
                    timeout=config.timeout_seconds,
                )
                if response.is_error:
                    failures.append(f"{label}: {_http_error_detail(response)}")
                    continue
                payload = response.json()
                try:
                    content = payload["choices"][0]["message"]["content"]
                except (KeyError, IndexError, TypeError) as exc:
                    fields = ", ".join(payload.keys()) if isinstance(payload, dict) else "non-object JSON"
                    raise ValueError(f"unexpected response format (top-level fields: {fields})") from exc
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("model returned empty or non-text content")
                self.last_used_model = config.name
                self.fallback_used = label == "secondary"
                return content.strip()
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                if isinstance(exc, httpx.HTTPStatusError):
                    failures.append(f"{label}: HTTP {exc.response.status_code}")
                else:
                    detail = _safe_error_detail(str(exc))
                    failures.append(f"{label}: {detail}")
        raise ModelFallbackError(
            "Both model attempts failed (" + "; ".join(failures) + ")"
        )

    def complete_stream(
        self,
        messages: list[dict],
        on_chunk: Callable[[str], None],
        on_reset: Callable[[], None],
    ) -> str:
        failures: list[str] = []
        self.last_used_model = None
        self.fallback_used = False
        self.last_attempt_count = 0

        for label, config in (("primary", self.primary), ("secondary", self.secondary)):
            if not config.api_key:
                failures.append(f"{label}: not configured")
                continue

            self.last_attempt_count += 1
            chunks: list[str] = []
            try:
                with httpx.stream(
                    "POST",
                    f"{config.api_url.rstrip('/')}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {config.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": config.name,
                        "messages": messages,
                        "temperature": 0,
                        "max_tokens": 300,
                        "stream": True,
                    },
                    timeout=config.timeout_seconds,
                ) as response:
                    if response.is_error:
                        response.read()
                        failures.append(f"{label}: {_http_error_detail(response)}")
                        continue

                    for line in response.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if not data or data == "[DONE]":
                            continue
                        event = json.loads(data)
                        choices = event.get("choices", []) if isinstance(event, dict) else []
                        if not choices:
                            continue
                        delta = choices[0].get("delta", {})
                        content = delta.get("content") if isinstance(delta, dict) else None
                        if content:
                            if not isinstance(content, str):
                                raise ValueError("model returned non-text stream content")
                            chunks.append(content)
                            on_chunk(content)

                if not chunks:
                    raise ValueError("model returned an empty stream")
                self.last_used_model = config.name
                self.fallback_used = label == "secondary"
                return "".join(chunks)
            except (
                httpx.HTTPError,
                json.JSONDecodeError,
                KeyError,
                IndexError,
                TypeError,
                ValueError,
            ) as exc:
                if chunks:
                    on_reset()
                if isinstance(exc, httpx.HTTPStatusError):
                    failures.append(f"{label}: HTTP {exc.response.status_code}")
                else:
                    failures.append(f"{label}: {_safe_error_detail(str(exc))}")

        raise ModelFallbackError(
            "Both model attempts failed (" + "; ".join(failures) + ")"
        )
