"""models.yaml and the two backends. No test reaches the network: the Anthropic
backend gets a fake client, the OpenAI-compatible one an httpx2 MockTransport."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from PIL import Image as PILImage

from assetpipe.config import PROJECT_ROOT
from assetpipe.llm.backends import (
    MAX_IMAGE_SIDE,
    AnthropicBackend,
    Image,
    LlmError,
    OpenAICompatibleBackend,
    Usage,
    build_backend,
    encode_image,
)
from assetpipe.llm.config import (
    ModelsError,
    ModelSpec,
    TokenPrice,
    load_models,
    parse_models,
)

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"],
          "additionalProperties": False}


# --- models.yaml ------------------------------------------------------------------


def models_yaml(tmp_path: Path, models: str = "", roles: str = "") -> str:
    for name in ("classifier", "concept_judge", "asset_judge", "kit_planner"):
        (tmp_path / f"{name}.md").write_text(f"the {name} prompt", encoding="utf-8")
    return f"""
models:
  m:
    backend: anthropic
    model: claude-x
    price: {{input_per_mtok: 1, output_per_mtok: 2}}
{models}
roles:
  classifier: {{model: m, prompt: classifier.md}}
  concept_judge: {{model: m, prompt: concept_judge.md}}
  asset_judge: {{model: m, prompt: asset_judge.md{roles}}}
  kit_planner: {{model: m, prompt: kit_planner.md}}
"""


def test_the_shipped_file_reads() -> None:
    config = load_models()
    assert config.roles["concept_judge"].model == "haiku"
    assert not config.roles["concept_judge"].auto  # off until you trust it
    assert config.prices()["claude-sonnet-5-5"] == TokenPrice(2.00, 10.00)
    assert config.models["sonnet"].thinking == "between_tools"  # Sonnet 5.5 refuses "disabled"


def test_a_role_version_names_model_prompt_and_its_hash(tmp_path: Path) -> None:
    raw = models_yaml(tmp_path)
    before = parse_models(raw, tmp_path).version("asset_judge")
    assert before.startswith("m@claude-x+asset_judge.md@")
    (tmp_path / "asset_judge.md").write_text("an edited prompt", encoding="utf-8")
    after = parse_models(raw, tmp_path).version("asset_judge")
    assert after != before  # an edit starts a new agreement record by itself


def test_the_version_follows_an_overriding_model(tmp_path: Path) -> None:
    raw = models_yaml(tmp_path, models="  n: {backend: anthropic, model: claude-y}")
    assert parse_models(raw, tmp_path).version("asset_judge", "n").startswith("n@claude-y+")


@pytest.mark.parametrize(
    ("models", "roles", "message"),
    [
        ("  n: {backend: grpc, model: x}", "", "backend must be one of"),
        ("  n: {backend: openai_compatible, model: x}", "", "needs a base_url"),
        ("  n: {backend: anthropic}", "", "needs a model id"),
        ("  n: {backend: anthropic, model: x, thinking: lots}", "", "thinking must be one of"),
        ("  n: {backend: anthropic, model: x, effort: huge}", "", "effort must be one of"),
        ("  n: {backend: anthropic, model: x, price: {input_per_mtok: -1, output_per_mtok: 1}}", "",
         "cannot be negative"),
        ("  n: {backend: anthropic, model: claude-x, price: {input_per_mtok: 3, output_per_mtok: 2}}", "",
         "two different prices"),
        ("", ", auto_threshold: 1.5", "at most 1"),
        ("", ", auto: yes please", "true or false"),
    ],
)
def test_a_malformed_models_file_is_refused(tmp_path: Path, models: str, roles: str, message: str) -> None:
    with pytest.raises(ModelsError, match=message):
        parse_models(models_yaml(tmp_path, models, roles), tmp_path)


def test_a_missing_prompt_or_role_is_refused(tmp_path: Path) -> None:
    raw = models_yaml(tmp_path)
    (tmp_path / "concept_judge.md").unlink()
    with pytest.raises(ModelsError, match="prompt file 'concept_judge.md' not found"):
        parse_models(raw, tmp_path)
    with pytest.raises(ModelsError, match="missing role"):
        parse_models(raw.replace("  classifier: {model: m, prompt: classifier.md}\n", ""), tmp_path)


def test_only_a_judge_has_an_auto_mode(tmp_path: Path) -> None:
    raw = models_yaml(tmp_path).replace("classifier: {model: m, prompt: classifier.md}",
                                        "classifier: {model: m, prompt: classifier.md, auto: true}")
    with pytest.raises(ModelsError, match="only a judge"):
        parse_models(raw, tmp_path)


# --- images -----------------------------------------------------------------------


def test_an_image_is_scaled_down_and_flattened(tmp_path: Path) -> None:
    path = tmp_path / "big.png"
    PILImage.new("RGBA", (2048, 1024), (255, 0, 0, 0)).save(path)
    image = PILImage.open(io.BytesIO(base64.b64decode(encode_image(path))))
    assert image.mode == "RGB"
    assert image.size == (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE // 2)
    assert image.getpixel((0, 0)) == (235, 235, 235)  # transparent shows the backdrop


# --- anthropic --------------------------------------------------------------------


class FakeMessages:
    def __init__(self, reply: Any) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.reply


def anthropic_reply(text: str, stop_reason: str = "end_turn", thinking: bool = False) -> SimpleNamespace:
    content = [SimpleNamespace(type="thinking", thinking="")] if thinking else []
    content.append(SimpleNamespace(type="text", text=text))
    return SimpleNamespace(stop_reason=stop_reason, content=content,
                           usage=SimpleNamespace(input_tokens=1500, output_tokens=90))


def claude(reply: Any, **spec: Any) -> tuple[AnthropicBackend, FakeMessages]:
    messages = FakeMessages(reply)
    model = ModelSpec(key="k", backend="anthropic", model="claude-x", **spec)
    return AnthropicBackend(SimpleNamespace(messages=messages), model), messages  # type: ignore[arg-type]


@pytest.fixture
def png(tmp_path: Path) -> Path:
    path = tmp_path / "a.png"
    PILImage.new("RGB", (16, 16), (10, 20, 30)).save(path)
    return path


def test_claude_gets_text_and_images_in_order_and_a_constrained_reply(png: Path) -> None:
    backend, messages = claude(anthropic_reply('{"ok": true}', thinking=True), effort="low")
    reply = backend.complete("sys", ["candidate 1", Image(png)], SCHEMA, max_tokens=500, timeout=30)
    assert reply.data == {"ok": True}  # the text block, past the thinking block
    assert reply.usage == Usage("claude-x", 1500, 90)
    (call,) = messages.calls
    blocks = call["messages"][0]["content"]
    assert [b["type"] for b in blocks] == ["text", "image"]
    assert blocks[1]["source"]["media_type"] == "image/png"
    assert call["output_config"] == {"format": {"type": "json_schema", "schema": SCHEMA}, "effort": "low"}
    assert "thinking" not in call  # adaptive is the default: sent as nothing
    assert call["timeout"] == 30


@pytest.mark.parametrize("thinking", ["disabled", "between_tools"])
def test_claude_thinking_is_sent_as_configured(thinking: str) -> None:
    backend, messages = claude(anthropic_reply('{"ok": true}'), thinking=thinking)
    backend.complete("sys", ["x"], SCHEMA, max_tokens=10, timeout=5)
    assert messages.calls[0]["thinking"] == {"type": thinking}


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (anthropic_reply("{}", stop_reason="refusal"), "stopped early: refusal"),
        (anthropic_reply("{}", stop_reason="max_tokens"), "stopped early: max_tokens"),
        (anthropic_reply("sure! here it is"), "not JSON"),
        (anthropic_reply("[1, 2]"), "not a JSON object"),
    ],
)
def test_an_unusable_claude_reply_is_billed_with_its_tokens(reply: Any, message: str) -> None:
    backend, _ = claude(reply)
    with pytest.raises(LlmError, match=message) as caught:
        backend.complete("sys", ["x"], SCHEMA, max_tokens=10, timeout=5)
    assert caught.value.billed
    assert caught.value.usage == Usage("claude-x", 1500, 90)


# --- openai_compatible ------------------------------------------------------------

LOCAL = ModelSpec(key="local", backend="openai_compatible", model="qwen-vl", base_url="http://llm:11434/v1")


def completion(text: str, finish: str = "stop") -> dict[str, Any]:
    return {"choices": [{"finish_reason": finish, "message": {"content": text}}],
            "usage": {"prompt_tokens": 700, "completion_tokens": 50}}


def openai(handler, key: str | None = None) -> tuple[OpenAICompatibleBackend, list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        sent.append({"url": str(request.url), "auth": request.headers.get("authorization"),
                     "body": json.loads(request.content)})
        return handler(len(sent))

    client = httpx2.Client(transport=httpx2.MockTransport(record))
    return OpenAICompatibleBackend(client, LOCAL, key), sent


def test_an_openai_compatible_call_sends_images_as_data_urls(png: Path) -> None:
    backend, sent = openai(lambda _: httpx2.Response(200, json=completion('{"ok": false}')), key="sk-or")
    reply = backend.complete("sys", ["look", Image(png)], SCHEMA, max_tokens=200, timeout=30)
    assert reply.data == {"ok": False}
    assert reply.usage == Usage("qwen-vl", 700, 50)
    (request,) = sent
    assert request["url"] == "http://llm:11434/v1/chat/completions"
    assert request["auth"] == "Bearer sk-or"
    body = request["body"]
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    image = body["messages"][1]["content"][1]
    assert image["image_url"]["url"].startswith("data:image/png;base64,")
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA


def test_an_endpoint_refusing_json_schema_is_asked_with_json_object_once() -> None:
    def handler(n: int) -> httpx2.Response:
        if n == 1:
            return httpx2.Response(400, json={"error": "response_format json_schema is not supported"})
        return httpx2.Response(200, json=completion('{"ok": true}'))

    backend, sent = openai(handler)
    assert backend.complete("sys", ["x"], SCHEMA, max_tokens=10, timeout=5).data == {"ok": True}
    assert sent[1]["body"]["response_format"] == {"type": "json_object"}
    assert json.dumps(SCHEMA) in sent[1]["body"]["messages"][0]["content"]
    assert sent[1]["auth"] is None  # no key: a local server
    backend.complete("sys", ["x"], SCHEMA, max_tokens=10, timeout=5)
    assert len(sent) == 3  # remembered: no second refused attempt


@pytest.mark.parametrize(
    ("response", "message", "billed"),
    [
        (httpx2.Response(401, text="bad key"), r"refused the call \(401\)", False),
        (httpx2.Response(200, json=completion("{}", finish="length")), "stopped early: length", True),
        (httpx2.Response(200, json=completion("not json")), "not JSON", True),
        (httpx2.Response(200, json={"weird": 1}), "unexpected response", True),
    ],
)
def test_openai_compatible_failures(response: httpx2.Response, message: str, billed: bool) -> None:
    backend, _ = openai(lambda _: response)
    with pytest.raises(LlmError, match=message) as caught:
        backend.complete("sys", ["x"], SCHEMA, max_tokens=10, timeout=5)
    assert caught.value.billed is billed


def test_an_unreachable_endpoint_is_not_billed() -> None:
    def fail(_: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused")

    backend = OpenAICompatibleBackend(httpx2.Client(transport=httpx2.MockTransport(fail)), LOCAL, None)
    with pytest.raises(LlmError, match="unreachable") as caught:
        backend.complete("sys", ["x"], SCHEMA, max_tokens=10, timeout=5)
    assert not caught.value.billed


# --- choosing ---------------------------------------------------------------------


def test_a_backend_exists_only_with_its_key() -> None:
    claude_spec = ModelSpec(key="c", backend="anthropic", model="claude-x")
    assert build_backend(claude_spec, {}) is None
    assert isinstance(build_backend(claude_spec, {"ANTHROPIC_API_KEY": "sk"}), AnthropicBackend)
    routed = ModelSpec(key="r", backend="openai_compatible", model="m", base_url="https://x/v1",
                       api_key_env="OPENROUTER_API_KEY")
    assert build_backend(routed, {"ANTHROPIC_API_KEY": "sk"}) is None
    assert isinstance(build_backend(routed, {"OPENROUTER_API_KEY": "sk-or"}), OpenAICompatibleBackend)
    assert isinstance(build_backend(LOCAL, {}), OpenAICompatibleBackend)  # a local server needs none


def test_the_shipped_prompts_exist() -> None:
    for role in load_models().roles.values():
        assert role.prompt.is_relative_to(PROJECT_ROOT / "prompts")
        assert role.prompt_text.strip()
