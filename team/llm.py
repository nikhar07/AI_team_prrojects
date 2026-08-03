"""Minimal Ollama client using only the Python standard library.

Talks to the Ollama REST API at http://localhost:11434/api/chat.
No third-party dependencies -> works on any Python 3.10+.
"""

from __future__ import annotations

import json
import urllib.request

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:1.5b"  # fast default; big models are much slower
# How many generations Ollama may run in parallel on this model. The company
# runs specialist agents in parallel threads, so letting Ollama serve up to
# this many concurrent requests makes the whole run much faster on a multi-core
# machine (agents interleave instead of queueing one-after-another).
DEFAULT_NUM_PARALLEL = 4


class OllamaError(RuntimeError):
    pass


class LLM:
    """A small wrapper around Ollama's chat API."""

    def __init__(self, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST):
        self.model = model
        self.host = host.rstrip("/")

    def chat(self, messages: list[dict], temperature: float = 0.3,
             max_tokens: int = 1024, stream: bool = False, num_ctx: int = 8192,
             stop: list[str] | None = None,
             num_parallel: int = DEFAULT_NUM_PARALLEL) -> str:
        """Send a chat conversation; returns the assistant's text reply.

        `stop` is a list of stop sequences — when the model hits one it stops
        generating immediately. This makes JSON/plan responses *much* faster
        (we stop at the closing brace instead of rambling on).
        """
        options = {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": num_ctx,
            # allow several agents' generations to run concurrently
            "num_parallel": num_parallel,
        }
        if stop:
            options["stop"] = stop
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": options,
        }
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=1800) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.host} ({exc}). "
                "Make sure it is running: `ollama serve`"
            ) from exc

        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Bad response from Ollama: {body[:300]}") from exc

        if data.get("error"):
            raise OllamaError(data["error"])

        return data.get("message", {}).get("content", "").strip()

    def models(self) -> list[str]:
        """List models available on the local server."""
        req = urllib.request.Request(f"{self.host}/api/tags")
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [m["name"] for m in data.get("models", [])]
