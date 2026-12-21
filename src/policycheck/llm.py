"""LLM layer: one transport for any OpenAI-compatible endpoint.

Features: role-based routing, strict JSON-schema output, pydantic validation
with one repair retry, content-hash caching, backoff on transient errors, and
per-call accounting (tokens, latency, repairs, cache hits, cost).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import httpx
from pydantic import BaseModel, ValidationError

from .config import Config, RoleCfg
from .store import Store


class LLMError(RuntimeError):
    pass


@dataclass
class Usage:
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    cache_hit: bool = False
    repairs: int = 0
    cost_usd: float = 0.0
    backend: str = ""
    model: str = ""
    error: str = ""

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            tokens_in=self.tokens_in + other.tokens_in,
            tokens_out=self.tokens_out + other.tokens_out,
            latency_ms=self.latency_ms + other.latency_ms,
            cache_hit=self.cache_hit and other.cache_hit,
            repairs=self.repairs + other.repairs,
            cost_usd=self.cost_usd + other.cost_usd,
            backend=self.backend or other.backend,
            model=self.model or other.model,
            error=self.error or other.error,
        )


# ---------------------------------------------------------------------------
# Strict JSON schema generation
# ---------------------------------------------------------------------------
def to_strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Inline $refs, drop annotations/defaults, require every property, forbid extras."""
    raw = model.model_json_schema()
    defs = raw.get("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                resolved = resolve(defs[name])
                extra = {k: resolve(v) for k, v in node.items() if k != "$ref"}
                if isinstance(resolved, dict):
                    out = dict(resolved)
                    out.update(extra)
                    return out
                return resolved
            out: dict[str, Any] = {}
            for k, v in node.items():
                if k in ("title", "default", "$defs"):
                    continue
                out[k] = resolve(v)
            if out.get("type") == "object" and "properties" in out:
                out["required"] = list(out["properties"].keys())
                out["additionalProperties"] = False
            return out
        if isinstance(node, list):
            return [resolve(x) for x in node]
        return node

    return resolve(raw)


# ---------------------------------------------------------------------------
# HTTP calls
# ---------------------------------------------------------------------------
def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            r = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        except httpx.HTTPError as e:
            last_exc = e
            time.sleep(min(8.0, 1.5 * (2**attempt)) + random.random() * 0.5)
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            retry_after = r.headers.get("retry-after")
            delay = min(20.0, 2.0 * (2**attempt))
            try:
                if retry_after:
                    delay = min(20.0, float(retry_after))
            except ValueError:
                pass
            time.sleep(delay + random.random() * 0.5)
            last_exc = LLMError(f"{r.status_code}: {r.text[:300]}")
            continue
        if r.status_code >= 400:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:500]}")
        return r
    raise LLMError(f"request failed after retries: {last_exc}")


def _strip_fences(content: str) -> str:
    s = content.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


class _Backend:
    def __init__(self, cfg: Config, name: str):
        self.cfg = cfg
        self.name = name
        self.bcfg = cfg.llm.backends[name]

    def complete(self, role_cfg: RoleCfg, system: str, user: str, schema: dict[str, Any],
                 messages_override: list[dict[str, str]] | None = None) -> tuple[str, int, int]:
        raise NotImplementedError


class OpenAICompatBackend(_Backend):
    def complete(self, role_cfg: RoleCfg, system: str, user: str, schema: dict[str, Any],
                 messages_override: list[dict[str, str]] | None = None) -> tuple[str, int, int]:
        key = self.cfg.api_key(self.name)
        if not key:
            raise LLMError(
                f"no API key for backend '{self.name}' (set {self.bcfg.api_key_env} in .env)"
            )
        messages = messages_override or [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        payload: dict[str, Any] = {
            "model": role_cfg.model,
            "messages": messages,
            "temperature": role_cfg.temperature,
            # NOTE: Gemini's OpenAI-compat layer accepts max_tokens; max_output_tokens is a 400.
            "max_tokens": role_cfg.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "result", "strict": True, "schema": schema},
            },
        }
        if role_cfg.reasoning_effort:
            payload["reasoning_effort"] = role_cfg.reasoning_effort
        if role_cfg.seed is not None:
            payload["seed"] = role_cfg.seed
        url = self.bcfg.base_url.rstrip("/") + "/chat/completions"
        r = _post_json(url, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                       payload, timeout=180.0)
        data = r.json()
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected response shape: {str(data)[:300]}") from e
        if not content:
            raise LLMError(f"empty content (finish_reason={choice.get('finish_reason')})")
        u = data.get("usage") or {}
        return content, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)


def make_backend(cfg: Config, name: str) -> OpenAICompatBackend:
    return OpenAICompatBackend(cfg, name)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
class LLMProtocol(Protocol):
    def json(self, role: str, system: str, user: str, schema: type[BaseModel]) -> tuple[BaseModel, Usage]: ...


class LLMRouter:
    def __init__(self, cfg: Config, store: Store | None = None, use_cache: bool = True):
        self.cfg = cfg
        self.store = store
        self.use_cache = use_cache
        self._backends: dict[str, _Backend] = {}

    def _backend(self, name: str) -> _Backend:
        if name not in self._backends:
            self._backends[name] = make_backend(self.cfg, name)
        return self._backends[name]

    def _cache_key(self, role: str, role_cfg: RoleCfg, system: str, user: str,
                   schema: dict[str, Any]) -> str:
        payload = {
            "role": role, "backend": role_cfg.backend,
            "model": role_cfg.model, "system": system, "user": user, "schema": schema,
            "temperature": role_cfg.temperature, "max_tokens": role_cfg.max_tokens,
            "reasoning_effort": role_cfg.reasoning_effort, "seed": role_cfg.seed,
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def json(self, role: str, system: str, user: str, schema: type[BaseModel]) -> tuple[BaseModel, Usage]:
        role_cfg = self.cfg.role(role)
        backend = self._backend(role_cfg.backend)
        js = to_strict_schema(schema)
        key = self._cache_key(role, role_cfg, system, user, js)
        if self.use_cache and self.store is not None:
            cached = self.store.cache_get(key)
            if cached is not None:
                try:
                    parsed_cached = schema.model_validate_json(cached)
                except ValidationError:
                    parsed_cached = None
                if parsed_cached is not None:
                    if self.store is not None:
                        self.store.log_call(role=role, backend=role_cfg.backend, model=role_cfg.model,
                                            cache_hit=True, ok=True, cost_usd=0.0)
                    return parsed_cached, Usage(
                        cache_hit=True, backend=role_cfg.backend, model=role_cfg.model
                    )
        usage = Usage(backend=role_cfg.backend, model=role_cfg.model)
        t0 = time.perf_counter()
        messages: list[dict[str, str]] | None = None
        last_err = ""
        try:
            for attempt in range(2):
                content, tin, tout = backend.complete(role_cfg, system, user, js, messages)
                usage.tokens_in += tin
                usage.tokens_out += tout
                try:
                    parsed = schema.model_validate_json(_strip_fences(content))
                except (ValidationError, ValueError) as e:
                    last_err = str(e)[:800]
                    usage.repairs += 1
                    if attempt == 0:
                        messages = [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                            {"role": "assistant", "content": content},
                            {"role": "user", "content":
                                "Your previous reply was invalid: " + last_err +
                                ". Reply with ONLY valid JSON that conforms to the schema."},
                        ]
                        continue
                    raise LLMError(f"schema validation failed after repair retry: {last_err}") from e
                usage.latency_ms = int((time.perf_counter() - t0) * 1000)
                usage.cost_usd = self.cfg.cost_usd(role_cfg.model, usage.tokens_in, usage.tokens_out)
                if self.store is not None:
                    self.store.cache_set(key, role, role_cfg.model, parsed.model_dump_json())
                    self.store.log_call(role=role, backend=role_cfg.backend, model=role_cfg.model,
                                        tokens_in=usage.tokens_in, tokens_out=usage.tokens_out,
                                        latency_ms=usage.latency_ms, cache_hit=False,
                                        repairs=usage.repairs, ok=True, cost_usd=usage.cost_usd)
                return parsed, usage
            raise LLMError(last_err or "LLM call failed")
        except LLMError as e:
            usage.error = str(e)[:500]
            usage.latency_ms = int((time.perf_counter() - t0) * 1000)
            if self.store is not None:
                self.store.log_call(role=role, backend=role_cfg.backend, model=role_cfg.model,
                                    tokens_in=usage.tokens_in, tokens_out=usage.tokens_out,
                                    latency_ms=usage.latency_ms, cache_hit=False,
                                    repairs=usage.repairs, ok=False, error=usage.error)
            raise


# ---------------------------------------------------------------------------
# Stub for tests (no network)
# ---------------------------------------------------------------------------
Handler = Callable[[str, str, str, type[BaseModel]], Any]


class StubLLM:
    """Deterministic stand-in: handler(role, system, user, schema) -> model | dict | str."""

    def __init__(self, handler: Handler):
        self.handler = handler
        self.calls: list[str] = []

    def json(self, role: str, system: str, user: str, schema: type[BaseModel]) -> tuple[BaseModel, Usage]:
        self.calls.append(role)
        out = self.handler(role, system, user, schema)
        if isinstance(out, schema):
            return out, Usage(backend="stub", model="stub")
        if isinstance(out, str):
            return schema.model_validate_json(out), Usage(backend="stub", model="stub")
        return schema.model_validate(out), Usage(backend="stub", model="stub")
