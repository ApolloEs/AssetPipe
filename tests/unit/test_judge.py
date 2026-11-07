"""The judge's question and the strict check of its answer, and the eval's arithmetic.
No network: the backend is a fake that returns a prepared reply."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image as PILImage

from assetpipe.judge.apply import APPLY, WAITING, Situation, asset_decision, rule
from assetpipe.judge.core import (
    AssetCase,
    Candidate,
    ConceptCase,
    Judge,
    JudgeError,
    Judgement,
    asset_content,
    concept_content,
    concept_labels,
    concept_schema,
)
from assetpipe.judge.eval import (
    NONE,
    Case,
    Outcome,
    concept_label,
    judge_concept_label,
    summarise,
)
from assetpipe.llm.backends import Image, LlmError, Reply, Usage
from assetpipe.llm.config import ModelSpec

USAGE = Usage("claude-x", 6000, 120)
CASE = ConceptCase(
    prompt="a ceramic teapot", size_m=0.25, can_edit=True, profile="prop: hard-surface props",
    candidates=[Candidate("r/a.png"), Candidate("r/b.png", (("back", "r/b-back.png"),))],
)


class FakeBackend:
    spec = ModelSpec(key="k", backend="anthropic", model="claude-x")

    def __init__(self, reply: dict[str, Any] | Exception) -> None:
        self.reply = reply
        self.calls: list[tuple] = []

    def complete(self, system, content, schema, *, max_tokens, timeout) -> Reply:
        self.calls.append((system, content, schema))
        if isinstance(self.reply, Exception):
            raise self.reply
        return Reply(self.reply, USAGE)


def concept_reply(**values: Any) -> dict[str, Any]:
    return {"decision": "accept", "chosen": "C2", "instruction": "", "scores": {"C1": 4, "C2": 8.5},
            "confidence": 0.9, "flags": [], "reason": "  C2 shows\nthe whole teapot ", **values}


def judge(reply: dict[str, Any] | Exception) -> tuple[Judge, FakeBackend]:
    backend = FakeBackend(reply)
    return Judge(backend, "the prompt", "v1", Path("/storage")), backend


# --- concept gate -----------------------------------------------------------------


def test_every_image_of_the_round_is_labelled() -> None:
    assert concept_labels(CASE) == {"C1": "r/a.png", "C2": "r/b.png", "C2-back": "r/b-back.png"}


def test_the_concept_content_labels_each_image_before_it() -> None:
    content = concept_content(CASE, Path("/storage"))
    assert "a ceramic teapot" in content[0] and "0.25 m" in content[0] and "prop:" in content[0]
    assert content[1] == "The candidates can be edited."
    assert content[2:4] == ["Candidate C1:", Image(Path("/storage/r/a.png"))]
    assert content[6] == "C2-back: the back view of candidate C2:"


def test_edit_is_offered_only_when_the_provider_can_edit() -> None:
    assert "edit" in concept_schema(CASE)["properties"]["decision"]["enum"]
    no_edit = ConceptCase(**{**CASE.__dict__, "can_edit": False})
    assert concept_schema(no_edit)["properties"]["decision"]["enum"] == ["accept", "regenerate"]
    assert concept_schema(CASE)["properties"]["scores"]["required"] == ["C1", "C2"]  # candidates, not views


def test_an_accept_is_stored_as_the_chosen_images_path() -> None:
    j, backend = judge(concept_reply(chosen="C2-back"))
    judgement = j.concept(CASE)
    assert judgement.chosen == "r/b-back.png"
    assert judgement.scores == {"r/a.png": 4.0, "r/b.png": 8.5}
    assert judgement.reason == "C2 shows the whole teapot"
    assert judgement.usage == USAGE
    assert backend.calls[0][0] == "the prompt"


def test_a_regenerate_chooses_nothing() -> None:
    j, _ = judge(concept_reply(decision="regenerate", chosen="C1", flags=["off_prompt"]))
    judgement = j.concept(CASE)
    assert (judgement.decision, judgement.chosen, judgement.flags) == ("regenerate", None, ("off_prompt",))


def test_an_edit_keeps_its_instruction() -> None:
    j, _ = judge(concept_reply(decision="edit", chosen="C1", instruction="show the whole handle"))
    assert j.concept(CASE).instruction == "show the whole handle"


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"chosen": "C9"}, "needs one of the images"),
        ({"chosen": ""}, "needs one of the images"),
        ({"decision": "edit", "chosen": "C1", "instruction": " "}, "needs an instruction"),
        ({"decision": "kill"}, "not allowed"),
        ({"scores": {"C1": 4}}, "cover exactly"),
        ({"scores": {"C1": 4, "C2": 11}}, "from 0 to 10"),
        ({"confidence": 1.2}, "from 0 to 1"),
        ({"confidence": True}, "from 0 to 1"),
        ({"flags": ["ugly"]}, "unknown flags"),
        ({"reason": ""}, "no reason"),
        ({"extra": 1}, "unexpected reply shape"),
    ],
)
def test_an_unusable_concept_judgement_is_refused_and_billed(values: dict, message: str) -> None:
    j, _ = judge(concept_reply(**values))
    with pytest.raises(JudgeError, match=message) as caught:
        j.concept(CASE)
    assert caught.value.billed and caught.value.usage == USAGE


def test_an_edit_is_refused_when_the_provider_cannot_edit() -> None:
    j, _ = judge(concept_reply(decision="edit", chosen="C1", instruction="x"))
    with pytest.raises(JudgeError, match="not allowed"):
        j.concept(ConceptCase(**{**CASE.__dict__, "can_edit": False}))


def test_a_failed_call_becomes_a_judge_error_with_its_billing() -> None:
    j, _ = judge(LlmError("the API is unreachable"))
    with pytest.raises(JudgeError, match="unreachable") as caught:
        j.concept(CASE)
    assert not caught.value.billed


# --- asset gate -------------------------------------------------------------------

ASSET = AssetCase(prompt="a teapot", size_m=0.25, source="r/src.png",
                  views=["r/f.png", "r/r.png", "r/b.png", "r/l.png"])


def test_the_asset_content_shows_the_source_then_four_named_views() -> None:
    content = asset_content(ASSET, Path("/s"))
    assert content[1:3] == ["The source image:", Image(Path("/s/r/src.png"))]
    assert content[3] == "The raw mesh, front view:" and content[9] == "The raw mesh, left view:"
    with pytest.raises(ValueError):
        asset_content(AssetCase(**{**ASSET.__dict__, "views": ["r/f.png"]}), Path("/s"))


def test_an_asset_judgement_parses_and_flags_are_kept_once() -> None:
    j, _ = judge({"decision": "regenerate", "front": "", "confidence": 0.7,
                  "flags": ["loose_parts", "loose_parts"], "reason": "the handle floats"})
    judgement = j.asset(ASSET)
    assert (judgement.decision, judgement.flags, judgement.front) == ("regenerate", ("loose_parts",), None)


def test_an_asset_judge_cannot_reject() -> None:
    j, _ = judge({"decision": "reject", "front": "front", "confidence": 0.9, "flags": [], "reason": "bad"})
    with pytest.raises(JudgeError, match="not allowed"):
        j.asset(ASSET)


def test_the_asset_judge_names_the_front_by_a_preview_view() -> None:
    j, backend = judge({"decision": "accept", "front": "right", "confidence": 0.9, "flags": [], "reason": "ok"})
    assert j.asset(ASSET).front == "right"
    schema = backend.calls[0][2]
    assert schema["properties"]["front"]["enum"] == ["front", "right", "back", "left", ""]
    assert "front" in schema["required"]


@pytest.mark.parametrize("front", ["up", "Front", 3])
def test_an_unknown_front_is_refused(front: Any) -> None:
    j, _ = judge({"decision": "accept", "front": front, "confidence": 0.9, "flags": [], "reason": "ok"})
    with pytest.raises(JudgeError, match="front must be one of"):
        j.asset(ASSET)


def _asset_situation(**values: Any) -> Situation:
    return Situation(gate="asset", gate_mode="auto", auto_allowed=True, threshold=0.8, regenerates=0,
                     max_regenerates=1, up_axis="+Y", **values)


def _accept(front: str | None) -> Judgement:
    return Judgement(decision="accept", front=front, confidence=0.95, flags=(), reason="ok")


def test_auto_waits_when_a_required_front_is_unknown() -> None:
    verdict = rule(_accept(None), None, _asset_situation(front_required=True))
    assert (verdict.action, verdict.reason) == (WAITING, "the judge could not tell which side is the front")
    assert rule(_accept("back"), None, _asset_situation(front_required=True)).action == APPLY
    assert rule(_accept(None), None, _asset_situation(front_required=False)).action == APPLY


def test_the_judge_never_regenerates_your_own_image() -> None:
    """Decision 0015: a regenerate would replace the image; an edit or an accept may apply."""
    base = dict(gate="concept", gate_mode="auto", auto_allowed=True, threshold=0.8, regenerates=0,
                max_regenerates=1, mode="single", profile="prop")
    regenerate = Judgement(decision="regenerate", confidence=0.95, flags=(), reason="blurry")
    verdict = rule(regenerate, None, Situation(upload=True, **base))
    assert (verdict.action, verdict.reason) == (WAITING, "a regenerate would replace your own image: a person decides")
    assert rule(regenerate, None, Situation(**base)).action == APPLY
    edit = Judgement(decision="edit", chosen="u.png", instruction="x", confidence=0.95, flags=(), reason="r")
    assert rule(edit, None, Situation(upload=True, **base)).action == APPLY
    accept = Judgement(decision="accept", chosen="u.png", confidence=0.95, flags=(), reason="r")
    assert rule(accept, None, Situation(upload=True, **base)).action == APPLY


def test_the_judges_accept_carries_its_front_to_the_gate() -> None:
    assert asset_decision(_accept("left")).front == "left"
    regenerate = Judgement(decision="regenerate", front="left", confidence=0.9, flags=(), reason="holes")
    assert asset_decision(regenerate).front is None  # a regenerate chooses no front


# --- the eval ---------------------------------------------------------------------


def test_your_accept_of_a_view_counts_as_its_candidate() -> None:
    subject = {"chosen": "r/b-back.png", "views": {"r/b.png": [{"view": "back", "path": "r/b-back.png"}]}}
    assert concept_label(subject, "accept") == "r/b.png"
    assert concept_label({"chosen": "r/a.png"}, "accept") == "r/a.png"
    assert concept_label({"chosen": None}, "kill") == NONE
    assert concept_label({"chosen": None, "edit": {}}, "regenerate") == NONE


def test_the_judges_edit_counts_as_none_and_its_view_as_its_candidate() -> None:
    edit = Judgement(decision="edit", chosen="r/a.png", instruction="x", confidence=1, flags=(), reason="r")
    assert judge_concept_label(edit, CASE) == NONE
    view = Judgement(decision="accept", chosen="r/b-back.png", confidence=1, flags=(), reason="r")
    assert judge_concept_label(view, CASE) == "r/b.png"


def _outcome(human: str, decision: str, chosen: str | None, confidence: float = 0.9,
             flags: tuple = (), cost: float | None = 0.001) -> Outcome:
    j = Judgement(decision=decision, chosen=chosen, confidence=confidence, flags=flags, reason="r")
    return Outcome(Case("d", human, "", concept=CASE), judgement=j, seconds=2.0, cost_usd=cost)


def test_the_summary_counts_agreement_picks_catches_and_would_auto() -> None:
    outcomes = [
        _outcome("r/b.png", "accept", "r/b.png"),  # agreed, same pick, would auto
        _outcome("r/a.png", "accept", "r/b.png"),  # agreed on accepting, another pick
        _outcome(NONE, "regenerate", None, confidence=0.5),  # caught, not confident
        _outcome(NONE, "accept", "r/a.png", flags=("cropped",)),  # missed, flagged
        Outcome(Case("d", NONE, "", concept=CASE), error="unreachable", cost_usd=None),
    ]
    s = summarise(outcomes, threshold=0.8)
    assert (s.cases, s.failed, s.agreed) == (5, 1, 3)
    assert (s.both_accepted, s.same_pick) == (2, 1)
    assert (s.you_refused, s.caught) == (2, 1)
    assert (s.would_auto, s.would_auto_agreed) == (2, 1)
    assert s.cost_usd == pytest.approx(0.004)


def test_judge_reads_images_from_its_root(tmp_path: Path) -> None:
    """The real Anthropic request is built from files under the storage root."""
    from types import SimpleNamespace

    from assetpipe.llm.backends import AnthropicBackend

    for name in ("a.png", "b.png", "b-back.png"):
        (tmp_path / "r").mkdir(exist_ok=True)
        PILImage.new("RGB", (8, 8)).save(tmp_path / "r" / name)
    backend = AnthropicBackend(SimpleNamespace(messages=None), FakeBackend.spec)  # type: ignore[arg-type]
    request = backend.request("p", concept_content(CASE, tmp_path), concept_schema(CASE), 100)
    kinds = [block["type"] for block in request["messages"][0]["content"]]
    assert kinds.count("image") == 3


def test_candidates_are_shown_in_a_fixed_shuffled_order() -> None:
    """Not the generator's order: the first eval found a model favouring the last position."""
    reordered = ConceptCase(**{**CASE.__dict__, "candidates": list(reversed(CASE.candidates))})
    assert concept_labels(reordered) == concept_labels(CASE)


def test_the_summary_counts_the_same_front_when_both_accepted() -> None:
    def asset_outcome(human_front: str | None, front: str | None, human: str = "accept") -> Outcome:
        j = Judgement(decision="accept", front=front, confidence=0.9, flags=(), reason="r")
        return Outcome(Case("d", human, "", asset=ASSET, human_front=human_front), judgement=j, cost_usd=0.0)

    s = summarise([
        asset_outcome("right", "right"),
        asset_outcome("back", "front"),
        asset_outcome(None, "front"),  # decided before fronts were recorded: not counted
    ], threshold=0.8)
    assert (s.both_accepted, s.front_cases, s.same_front) == (3, 2, 1)
