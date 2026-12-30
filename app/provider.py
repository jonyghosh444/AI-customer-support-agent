import time
from dataclasses import dataclass

import httpx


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

    def complete(self, messages: list[dict]) -> str:
        last_error: Exception | None = None
        for label, config in (("primary", self.primary), ("secondary", self.secondary)):
            if not config.api_key:
                last_error = RuntimeError(f"{label} model API key is not configured")
                continue
            started = time.monotonic()
            try:
                response = httpx.post(
                    f"{config.api_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"},
                    json={"model": config.name, "messages": messages, "temperature": 0},
                    timeout=config.timeout_seconds,
                )
                response.raise_for_status()
                self.last_used_model = config.name
                return response.json()["choices"][0]["message"]["content"]
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                last_error = exc
        raise ModelFallbackError(f"Both model providers failed: {last_error}")
