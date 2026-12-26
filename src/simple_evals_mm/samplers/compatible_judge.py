"""An explicitly addressed Chat Completions judge, independent of the model being evaluated."""

import re
from urllib.parse import urlsplit

import httpx

from simple_evals_mm import errors
from simple_evals_mm.models import Message, Response
from simple_evals_mm.samplers import registry
from simple_evals_mm.samplers.base import NOT_REPORTED, retry_call
from simple_evals_mm.samplers.openai_chat import OpenAIChatSampler


def validate(model: str | None, base_url: str | None, api_key_name: str | None) -> None:
    """Check public options before they can be printed or written to a job."""
    if base_url is None:
        if api_key_name is not None:
            raise errors.ConfigError("--judge-api-key-name requires --judge-base-url")
        return
    if not isinstance(model, str) or not model.strip():
        raise errors.ConfigError("--judge-base-url requires an explicit --judge-model")
    if api_key_name is not None and (not isinstance(api_key_name, str)
                                     or not re.fullmatch(r"[A-Z][A-Z0-9_]*_(KEY|TOKEN)", api_key_name)):
        raise errors.ConfigError("--judge-api-key-name expects a variable name ending in _KEY or _TOKEN")
    try:
        url = urlsplit(base_url)
        if (url.scheme in ("http", "https") and url.hostname and url.port != 0 and url.username is None
                and not re.search(r"[\s\\?#]", base_url)):
            return
    except (ValueError, AttributeError, TypeError):
        pass
    raise errors.ConfigError("--judge-base-url requires an HTTP(S) API root without credentials, query or fragment")


class _JudgeSpec(registry.SamplerSpec):
    def resolution(self) -> dict:
        # The shared chat client takes a CLI base URL, but the judge has its own flag.
        return {**super().resolution(), "base_url_from": "--judge-base-url"}


def resolve(model: str, base_url: str | None, api_key_name: str | None) -> registry.SamplerSpec:
    validate(model, base_url, api_key_name)
    if base_url is None:
        return registry.resolve(model)
    # A slash is part of the remote model ID. There is no provider or preset lookup.
    return _JudgeSpec(provider="compatible", model=model, base_url_source="--base-url",
                      api_key_name=api_key_name or "JUDGE_API_KEY", seed="off", request_timeout_s=3600)


class CompatibleJudge(OpenAIChatSampler):
    """Use the common image encoder and locks. Require only POST /chat/completions."""

    def preflight(self, timeout: float = 10.0) -> list[str]:
        try:
            self.prepare()
        except errors.SetupError as e:
            return [str(e)]
        return []

    def prepare(self) -> None:
        key = self.spec.api_key()
        if not key or not key.isascii() or not key.isprintable() or " " in key:
            raise errors.SetupError(f"{self.spec.api_key_name} is not a valid bearer token")
        self.endpoint_max_source = NOT_REPORTED
        self.prepared = True

    def request_body(self) -> dict:
        # No optional seed, token limit or sampling fields. Support endpoints with different defaults.
        return {}

    def _make_client(self):
        return httpx.Client(timeout=self.spec.request_timeout_s, follow_redirects=False)

    def __call__(self, messages: list[Message], tools=None, seed=None) -> Response:
        self.ensure_prepared()
        key = self.spec.api_key()
        url = self.base_url().rstrip("/") + "/chat/completions"
        encoded = self.to_api_messages(messages)
        for msg, src in zip(encoded, messages, strict=True):
            if not src.images:
                msg["content"] = src.text
        body = {"model": self.spec.model, "messages": encoded}

        def send():
            # Error bodies and transport diagnostics can echo credentials. Only log the status.
            try:
                resp = self.client.post(url, json=body, headers={"Authorization": f"Bearer {key}"})
            except httpx.RequestError as exc:
                raise ConnectionError(type(exc).__name__) from None
            if resp.status_code in (408, 429) or resp.status_code >= 500:
                raise _TransientError(resp.status_code)
            if not resp.is_success:
                raise errors.SamplerError(f"judge returned HTTP {resp.status_code}")
            return _parse(resp, key)

        return retry_call(send, label="judge", max_tries=self.spec.max_tries,
                          max_rate_limit_tries=self.spec.max_rate_limit_tries, classify=_classify, sleep=self.sleep)


class _TransientError(Exception):
    pass


def _classify(exc):
    if isinstance(exc, _TransientError) and exc.args[0] == 429:
        return "rate"
    return "retry" if isinstance(exc, (ConnectionError, _TransientError)) else "fail"


def _parse(resp: httpx.Response, key: str) -> Response:
    try:
        data = resp.json()
        choice = data["choices"][0]
        text = choice["message"]["content"]
        finish = choice.get("finish_reason") or ""
        model, provider = data.get("model"), data.get("provider")
        usage = data.get("usage") or {}
        if data.get("error") or finish == "error" or not isinstance(text, str):
            raise ValueError
        if any(v is not None and (not isinstance(v, str) or key in v) for v in (text, finish, model, provider)):
            raise ValueError
        return Response(text=text, finish_reason=finish, model=model, provider=provider,
                        input_tokens=int(usage.get("prompt_tokens") or 0),
                        output_tokens=int(usage.get("completion_tokens") or 0),
                        cost_usd=float(usage["cost"]) if usage.get("cost") is not None else None)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        raise errors.SamplerError("invalid judge Chat Completions response") from None
