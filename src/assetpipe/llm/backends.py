"""One call to a model: a system prompt, text and images in, a JSON object out.

Two backends behind one method, complete():
- anthropic: the Anthropic SDK, the reply constrained by output_config's
  json_schema;
- openai_compatible: POST {base_url}/chat/completions with httpx2, images as
  data URLs, the reply constrained by response_format json_schema. An endpoint
  that refuses json_schema is asked once more with json_object (the schema then
  goes in the system prompt), and that is remembered for the process.

Either way the reply is parsed strictly: anything but one JSON object is an
LlmError, never a guess. Callers check the object's fields themselves.

Clients are injected, so tests pass fakes and never reach the network.
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import anthropic
import httpx2
from PIL import Image as PILImage

from assetpipe.llm.config import ModelSpec

# Longest side sent to a model. Enough to judge a shape; more only costs tokens.
MAX_IMAGE_SIDE = 768
# Transparent pixels (the previews, cut-out concepts) shown on a light grey
BACKDROP = (235, 235, 235)


@dataclass(frozen=True)
class Usage:
    """What a paid call used, as the API reported it: priced from models.yaml."""
    model: str
    input_tokens: int
    output_tokens: int


class LlmError(Exception):
    """No usable reply.

    billed: the call reached the API and was charged, even though its answer
    could not be used. usage: what it used, when the reply said.
    """

    def __init__(self, message: str, *, billed: bool = False, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.billed = billed
        self.usage = usage


@dataclass(frozen=True)
class Image:
    path: Path


Content = Sequence[str | Image]


@dataclass(frozen=True)
class Reply:
    data: dict[str, Any]
    usage: Usage | None


class Backend(Protocol):
    spec: ModelSpec

    def complete(
        self, system: str, content: Content, schema: dict[str, Any], *, max_tokens: int, timeout: float,
    ) -> Reply: ...


def encode_image(path: Path) -> str:
    """PNG, base64, at most MAX_IMAGE_SIDE on its longest side, no transparency."""
    with PILImage.open(path) as image:
        image.load()
        if image.mode in ("RGBA", "LA", "P"):
            rgba = image.convert("RGBA")
            flat = PILImage.new("RGB", rgba.size, BACKDROP)
            flat.paste(rgba, mask=rgba.getchannel("A"))
        else:
            flat = image.convert("RGB")
    flat.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buffer = io.BytesIO()
    flat.save(buffer, format="PNG")
    return base64.standard_b64encode(buffer.getvalue()).decode("ascii")


def parse_object(text: str, usage: Usage | None) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise LlmError(f"the reply is not JSON: {text[:80]!r}", billed=True, usage=usage) from None
    if not isinstance(data, dict):
        raise LlmError(f"the reply is not a JSON object: {text[:80]!r}", billed=True, usage=usage)
    return data


# --- anthropic --------------------------------------------------------------------


class AnthropicBackend:
    def __init__(self, client: anthropic.Anthropic, spec: ModelSpec) -> None:
        self._client = client
        self.spec = spec

    def request(self, system: str, content: Content, schema: dict[str, Any], max_tokens: int) -> dict[str, Any]:
        """The keyword arguments of messages.create, without the timeout."""
        blocks: list[dict[str, Any]] = []
        for part in content:
            if isinstance(part, Image):
                blocks.append({"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": encode_image(part.path)}})
            else:
                blocks.append({"type": "text", "text": part})
        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema}}
        if self.spec.effort:
            output_config["effort"] = self.spec.effort
        kwargs: dict[str, Any] = {
            "model": self.spec.model, "max_tokens": max_tokens, "system": system,
            "output_config": output_config, "messages": [{"role": "user", "content": blocks}],
        }
        if self.spec.thinking != "adaptive":  # adaptive is the default: sent as nothing
            kwargs["thinking"] = {"type": self.spec.thinking}
        return kwargs

    def complete(
        self, system: str, content: Content, schema: dict[str, Any], *, max_tokens: int, timeout: float,
    ) -> Reply:
        try:
            response = self._client.messages.create(
                **self.request(system, content, schema, max_tokens), timeout=timeout)
        except anthropic.APIStatusError as exc:
            raise LlmError(f"the API refused the call ({exc.status_code}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:  # includes timeouts
            raise LlmError(f"the API is unreachable: {exc}") from exc

        usage = _anthropic_usage(self.spec.model, response)
        if response.stop_reason != "end_turn":
            raise LlmError(f"the reply stopped early: {response.stop_reason}", billed=True, usage=usage)
        # With thinking on, thinking blocks come first: the answer is the text block
        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is None:
            raise LlmError("the reply has no text", billed=True, usage=usage)
        return Reply(parse_object(text, usage), usage)


def _anthropic_usage(model: str, response: Any) -> Usage | None:
    """The tokens the reply reports, or None if it reports none (the call is then unpriced)."""
    try:
        return Usage(model, int(response.usage.input_tokens), int(response.usage.output_tokens))
    except (AttributeError, TypeError, ValueError):
        return None


# --- openai_compatible ------------------------------------------------------------


class OpenAICompatibleBackend:
    def __init__(self, client: httpx2.Client, spec: ModelSpec, api_key: str | None) -> None:
        self._client = client
        self.spec = spec
        self._api_key = api_key
        self._json_object = False  # set once the endpoint refuses json_schema

    def request(self, system: str, content: Content, schema: dict[str, Any], max_tokens: int) -> dict[str, Any]:
        parts: list[dict[str, Any]] = []
        for part in content:
            if isinstance(part, Image):
                parts.append({"type": "image_url",
                              "image_url": {"url": f"data:image/png;base64,{encode_image(part.path)}"}})
            else:
                parts.append({"type": "text", "text": part})
        if self._json_object:
            system = (f"{system}\n\nReply with one JSON object and nothing else, matching this JSON "
                      f"schema:\n{json.dumps(schema)}")
            response_format: dict[str, Any] = {"type": "json_object"}
        else:
            response_format = {"type": "json_schema",
                               "json_schema": {"name": "reply", "schema": schema, "strict": True}}
        return {
            "model": self.spec.model, "max_tokens": max_tokens, "response_format": response_format,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": parts}],
        }

    def _post(self, body: dict[str, Any], timeout: float) -> httpx2.Response:
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        try:
            return self._client.post(f"{self.spec.base_url}/chat/completions", json=body,
                                     headers=headers, timeout=timeout)
        except httpx2.TransportError as exc:  # includes timeouts
            raise LlmError(f"{self.spec.base_url} is unreachable: {exc}") from exc

    def complete(
        self, system: str, content: Content, schema: dict[str, Any], *, max_tokens: int, timeout: float,
    ) -> Reply:
        response = self._post(self.request(system, content, schema, max_tokens), timeout)
        if response.status_code == 400 and not self._json_object and _refuses_schema(response):
            self._json_object = True
            response = self._post(self.request(system, content, schema, max_tokens), timeout)
        if response.status_code >= 400:
            raise LlmError(f"the endpoint refused the call ({response.status_code}): {response.text[:200]}")

        try:
            body = response.json()
            choice = body["choices"][0]
        except (ValueError, KeyError, IndexError, TypeError):
            raise LlmError(f"unexpected response: {response.text[:120]!r}", billed=True) from None
        usage = _openai_usage(self.spec.model, body)
        if choice.get("finish_reason") != "stop":
            raise LlmError(f"the reply stopped early: {choice.get('finish_reason')}", billed=True, usage=usage)
        text = (choice.get("message") or {}).get("content")
        if not isinstance(text, str):
            raise LlmError("the reply has no text", billed=True, usage=usage)
        return Reply(parse_object(text, usage), usage)


def _refuses_schema(response: httpx2.Response) -> bool:
    text = response.text.lower()
    return "response_format" in text or "json_schema" in text


def _openai_usage(model: str, body: Any) -> Usage | None:
    try:
        return Usage(model, int(body["usage"]["prompt_tokens"]), int(body["usage"]["completion_tokens"]))
    except (KeyError, TypeError, ValueError):
        return None


# --- choosing ---------------------------------------------------------------------


def api_key(spec: ModelSpec, keys: Mapping[str, str]) -> tuple[bool, str | None]:
    """(usable, key). keys: the environment's *_API_KEY values (Settings.llm_keys).

    A Claude model reads ANTHROPIC_API_KEY unless api_key_env names another. An
    openai_compatible model without api_key_env needs no key (a local server).
    """
    name = spec.api_key_env or ("ANTHROPIC_API_KEY" if spec.backend == "anthropic" else None)
    if name is None:
        return True, None
    key = keys.get(name)
    return bool(key), key


def build_backend(spec: ModelSpec, keys: Mapping[str, str], *, max_retries: int = 1) -> Backend | None:
    """The model's backend, or None when its API key is not configured."""
    usable, key = api_key(spec, keys)
    if not usable:
        return None
    if spec.backend == "anthropic":
        return AnthropicBackend(anthropic.Anthropic(api_key=key, max_retries=max_retries), spec)
    return OpenAICompatibleBackend(httpx2.Client(), spec, key)
