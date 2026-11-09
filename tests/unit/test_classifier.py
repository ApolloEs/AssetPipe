"""The classifiers: keyword matching, the LLM request and its strict parsing, and the choice
between them. No test here reaches the network: the Anthropic backend gets a fake client."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from assetpipe.classifier import build_classifier, profiles_version
from assetpipe.classifier.base import MAX_REASON, ClassifierError, Usage
from assetpipe.classifier.keywords import KeywordClassifier
from assetpipe.classifier.llm import LlmClassifier, system_prompt
from assetpipe.config import PROJECT_ROOT, load_settings
from assetpipe.contract.profile import list_profiles
from assetpipe.llm.backends import AnthropicBackend
from assetpipe.llm.config import load_models

PROFILES = list_profiles(PROJECT_ROOT / "profiles")
MODELS = load_models()
TEMPLATE = MODELS.roles["classifier"].prompt_text
REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


# --- keywords --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prompt", "mode", "profile"),
    [
        ("a pine tree in a planter", "single", "foliage"),
        ("Three tall Palm Trees", "single", "foliage"),  # case and plurals
        ("a few thorny bushes", "single", "foliage"),  # bushes -> bush
        ("a wooden crate with iron bands", "single", "prop"),
        ("a modular kit of sci-fi wall panels", "kit", "architecture"),  # wall: a grid piece
        ("a car with opening doors", "kit", "vehicle"),
        ("a rusty pickup truck", "single", "vehicle"),
        ("a goblin warrior", "single", "character"),
        ("two grey wolves", "single", "character"),  # an irregular plural, listed as its own keyword
        ("a steel sword with a leather grip", "single", "handheld"),
        ("a burning torch", "single", "handheld"),
        ("a loaf of bread", "single", "small_item"),
        ("a red health potion in a glass bottle", "single", "small_item"),
        ("a set of kitchen chairs", "kit", "prop"),
        ("a glowing crystal", "single", "prop"),  # no keyword at all
    ],
)
def test_keyword_cases(prompt: str, mode: str, profile: str) -> None:
    suggestion = KeywordClassifier().classify(prompt, PROFILES)
    assert (suggestion.mode, suggestion.profile) == (mode, profile)


def test_the_keyword_reason_names_the_matched_words() -> None:
    suggestion = KeywordClassifier().classify("an oak tree", PROFILES)
    assert suggestion.reason == "oak, tree → foliage; no kit words → single"


def test_kit_words_must_be_whole_words_in_order() -> None:
    # "kitchen" is not "kit", and "of set" is not "set of"
    assert KeywordClassifier().classify("a kitchen stool, one of a set", PROFILES).mode == "single"


def test_a_tie_goes_to_the_default_profile() -> None:
    suggestion = KeywordClassifier().classify("a tree growing out of a barrel", PROFILES)
    assert suggestion.profile == "prop"


def test_no_match_without_the_default_profile_fails() -> None:
    foliage_only = [p for p in PROFILES if p.name == "foliage"]
    with pytest.raises(ClassifierError, match="no 'prop' profile"):
        KeywordClassifier().classify("a glowing crystal", foliage_only)


# --- llm -------------------------------------------------------------------------


class FakeMessages:
    def __init__(self, reply: Any) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def reply(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)],
                           usage=SimpleNamespace(input_tokens=480, output_tokens=40))


def haiku(answer: Any) -> tuple[LlmClassifier, FakeMessages]:
    messages = FakeMessages(answer)
    backend = AnthropicBackend(SimpleNamespace(messages=messages), MODELS.models["haiku"])  # type: ignore[arg-type]
    return LlmClassifier(backend, TEMPLATE, "v-test"), messages


def answer(**values: Any) -> SimpleNamespace:
    return reply(json.dumps({"mode": "single", "profile": "foliage", "reason": "a tree", **values}))


def test_haiku_parses_a_valid_reply() -> None:
    classifier, _ = haiku(answer(reason="  a pine is\nvegetation  "))
    suggestion = classifier.classify("a pine tree", PROFILES)
    assert (suggestion.mode, suggestion.profile) == ("single", "foliage")
    assert suggestion.reason == "a pine is vegetation"  # whitespace folded for the gate
    assert classifier.version == "v-test"


def test_haiku_sends_the_prompt_and_constrains_the_reply() -> None:
    classifier, messages = haiku(answer())
    classifier.classify("a pine tree", PROFILES)
    (call,) = messages.calls
    assert call["model"] == "claude-haiku-5-5"
    assert "a pine tree" in call["messages"][0]["content"][0]["text"]
    assert "temperature" not in call  # Haiku 5.5 refuses non-default sampling
    assert call["thinking"] == {"type": "disabled"}  # a short, closed choice
    assert call["output_config"]["effort"] == "low"
    schema = call["output_config"]["format"]["schema"]
    assert schema["properties"]["mode"]["enum"] == ["single", "kit"]
    assert schema["properties"]["profile"]["enum"] == [
        "architecture", "character", "foliage", "handheld", "prop", "small_item", "vehicle"]


def test_the_system_prompt_lists_every_profile_and_the_single_bias() -> None:
    prompt = system_prompt(TEMPLATE, PROFILES)
    for profile in PROFILES:
        assert f"- {profile.name}: {profile.description}" in prompt
    assert 'When in doubt, choose "single"' in prompt


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (answer(mode="kitbash"), "unknown mode 'kitbash'"),
        (answer(profile="castle"), "unknown profile 'castle'"),
        (answer(reason=" "), "no reason"),
        (reply("```json\n{}\n```"), "not JSON"),  # constrained output never wraps in a fence
        (reply("I think it is a tree"), "not JSON"),
        (reply('{"mode": "single", "profile": "prop"}'), "unexpected reply shape"),
        (reply('["single", "prop", "x"]'), "not a JSON object"),
        (reply("{}", stop_reason="max_tokens"), "stopped early: max_tokens"),
        (reply("{}", stop_reason="refusal"), "stopped early: refusal"),
    ],
)
def test_haiku_refuses_anything_unexpected(bad: Any, message: str) -> None:
    classifier, _ = haiku(bad)
    with pytest.raises(ClassifierError, match=message) as caught:
        classifier.classify("a pine tree", PROFILES)
    assert caught.value.billed  # the call was answered, so it was charged


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (anthropic.APITimeoutError(request=REQUEST), "unreachable"),
        (anthropic.APIConnectionError(request=REQUEST), "unreachable"),
        (
            anthropic.AuthenticationError(
                "invalid x-api-key", response=httpx2.Response(401, request=REQUEST), body=None
            ),
            r"refused the call \(401\)",
        ),
    ],
)
def test_api_errors_become_classifier_errors(error: Exception, message: str) -> None:
    classifier, _ = haiku(error)
    with pytest.raises(ClassifierError, match=message) as caught:
        classifier.classify("a pine tree", PROFILES)
    assert not caught.value.billed


def test_a_long_reason_is_cut_to_one_line() -> None:
    classifier, _ = haiku(answer(reason="word " * 200))
    assert len(classifier.classify("a pine tree", PROFILES).reason) == MAX_REASON


# --- choosing the classifier -----------------------------------------------------

BASE = {"DATABASE_URL": "postgresql+psycopg://u:p@localhost:5432/db"}


def test_without_a_key_the_keyword_classifier_is_used() -> None:
    classifier = build_classifier(load_settings({**BASE, "ANTHROPIC_API_KEY": "  "}))
    assert classifier.version == f"keywords-1+{profiles_version(PROFILES)}"
    assert classifier.billed_as is None


def test_with_a_key_the_classifier_role_is_used() -> None:
    settings = load_settings({**BASE, "ANTHROPIC_API_KEY": "sk-ant-test"})
    classifier = build_classifier(settings)
    assert classifier.version == f"{MODELS.version('classifier')}+{profiles_version(PROFILES)}"
    assert classifier.version.startswith("haiku@claude-haiku-5-5+classifier.md@")
    assert classifier.billed_as == "anthropic"


def test_profiles_without_keywords_still_classify() -> None:
    bare = [replace(p, keywords=()) for p in PROFILES]
    assert KeywordClassifier().classify("a pine tree", bare).profile == "prop"



def test_haiku_reports_the_tokens_it_used() -> None:
    classifier, _ = haiku(answer())
    assert classifier.classify("a pine tree", PROFILES).usage == Usage("claude-haiku-5-5", 480, 40)


def test_an_unusable_reply_still_reports_its_tokens() -> None:
    classifier, _ = haiku(reply("not json"))
    with pytest.raises(ClassifierError) as caught:
        classifier.classify("a pine tree", PROFILES)
    assert caught.value.billed and caught.value.usage == Usage("claude-haiku-5-5", 480, 40)


def test_a_reply_without_usage_is_unpriced_not_an_error() -> None:
    bare = answer()
    del bare.usage
    classifier, _ = haiku(bare)
    assert classifier.classify("a pine tree", PROFILES).usage is None


def test_the_profiles_version_follows_what_the_classifier_is_shown() -> None:
    version = profiles_version(PROFILES)
    assert version.startswith("profiles@") and len(version) == len("profiles@") + 8
    assert profiles_version(PROFILES) == version  # stable
    assert profiles_version(PROFILES[:-1]) != version  # a profile fewer
    edited = [replace(PROFILES[0], description="something else"), *PROFILES[1:]]
    assert profiles_version(edited) != version
    rekeyed = [replace(PROFILES[0], keywords=("other",)), *PROFILES[1:]]
    assert profiles_version(rekeyed) != version


def test_a_bare_keyword_classifier_keeps_its_plain_version() -> None:
    assert KeywordClassifier().version == "keywords-1"
