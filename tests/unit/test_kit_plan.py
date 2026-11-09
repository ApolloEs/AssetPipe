"""A kit plan's rules, its form, and the planner. No database, no network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from assetpipe.contract.profile import Profile
from assetpipe.kits.plan import (
    FLOOR_PIVOT,
    MAX_PARTS,
    fallback_plan,
    parse_plan,
    part_key,
    placements_from_text,
    placements_to_text,
    plan_from_form,
    plan_warnings,
)
from assetpipe.kits.planner import KitPlanner, PlannerError, reply_schema, system_prompt
from assetpipe.llm.backends import Image, LlmError, Reply, Usage
from assetpipe.llm.config import ModelSpec

PROFILES = ("prop", "vehicle")


def part(**values: Any) -> dict[str, Any]:
    return {"name": "Thruster", "prompt": "a single rocket thruster", "size_m": 0.8, "box_m": None,
            "profile": "prop", "count": 1, "pivot": dict(FLOOR_PIVOT), "placements": [], **values}


def plan(*parts: dict, **values: Any) -> dict[str, Any]:
    return {"style": "white panels", "grid_m": None, "parts": list(parts or [part()]), **values}


def wall(width: float = 3.0, height: float = 2.0, depth: float = 0.25, **values: Any) -> dict[str, Any]:
    return part(name="Wall", box_m={"width": width, "height": height, "depth": depth}, **values)


def test_a_valid_plan_round_trips() -> None:
    parsed, errors = parse_plan(plan(part(count=4)), PROFILES)
    assert errors == []
    again, errors = parse_plan(parsed.to_json(), PROFILES)
    assert errors == []
    assert again == parsed
    assert parsed.parts[0].key == "thruster"
    assert parsed.parts[0].pivot == ("mid", "min", "mid")


def test_keys_stay_unique_when_names_repeat() -> None:
    parsed, _ = parse_plan(plan(part(), part(), part(name="Thruster!")), PROFILES)
    assert [p.key for p in parsed.parts] == ["thruster", "thruster_2", "thruster_3"]
    assert part_key("???", set()) == "part"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"name": " "}, "needs a name"),
        ({"prompt": ""}, "needs a prompt"),
        ({"profile": "castle"}, "choose a profile"),
        ({"profile": None}, "choose a profile"),
        ({"count": 0}, "count must be"),
        ({"count": True}, "count must be"),
        ({"count": "four"}, "count must be"),
        ({"size_m": 0}, "size must be"),
        ({"size_m": True}, "size must be"),
        ({"size_m": "big"}, "size must be"),
        ({"size_m": float("nan")}, "size must be"),
        ({"pivot": {"x": "mid", "y": "low", "z": "mid"}}, "the pivot needs"),
        ({"pivot": None}, "the pivot needs"),
        ({"placements": "here"}, "placements must be"),
        ({"placements": [{"x": 1, "y": 0}]}, "placements must be"),
        ({"count": 2, "placements": [{"x": 1, "y": 0, "z": 0, "turn": 0}]}, "1 placement(s) for a count of 2"),
        ({"box_m": {"width": 1, "height": 1, "depth": 1}}, "a box needs a grid size"),
    ],
)
def test_a_bad_part_is_named_and_nothing_comes_back(change: dict, message: str) -> None:
    parsed, errors = parse_plan(plan(part(**change)), PROFILES)
    assert parsed is None
    assert any(message in error and error.startswith("part 1") for error in errors), errors


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (plan(style=""), "the style must be"),
        (plan(style="x" * 201), "the style must be"),
        (plan(grid_m=0), "the grid size must be"),
        (plan(grid_m="wide"), "the grid size must be"),
        ({"style": "s", "parts": []}, "at least one part"),
        ({"style": "s"}, "at least one part"),
        (plan(*[part()] * (MAX_PARTS + 1)), f"at most {MAX_PARTS} parts"),
    ],
)
def test_a_bad_plan_is_refused(data: dict, message: str) -> None:
    parsed, errors = parse_plan(data, PROFILES)
    assert parsed is None
    assert any(message in error for error in errors), errors


def test_every_problem_is_listed_at_once() -> None:
    _, errors = parse_plan(plan(part(prompt=""), part(count=0), style=""), PROFILES)
    assert len(errors) == 3


def test_a_grid_part_takes_its_size_from_its_box() -> None:
    parsed, errors = parse_plan(plan(wall(size_m=99), grid_m=0.5), PROFILES)
    assert errors == []
    assert parsed.parts[0].size_m == 3.0
    assert parsed.parts[0].box_m == (3.0, 2.0, 0.25)


def test_a_grid_part_needs_a_box_on_the_grid() -> None:
    _, errors = parse_plan(plan(part(), grid_m=0.5), PROFILES)
    assert "needs a box" in errors[0]
    _, errors = parse_plan(plan(wall(width=3.2), grid_m=0.5), PROFILES)
    assert "width 3.2 m is not a multiple of the 0.5 m grid" in errors[0]


def test_a_thickness_of_at_most_half_a_cell_is_exempt() -> None:
    assert parse_plan(plan(wall(depth=0.25), grid_m=0.5), PROFILES)[1] == []
    _, errors = parse_plan(plan(wall(depth=0.3), grid_m=0.5), PROFILES)
    assert "depth 0.3 m" in errors[0]


def test_grid_multiples_survive_rounding() -> None:
    assert parse_plan(plan(wall(width=0.3 * 7, height=0.3 * 7, depth=0.1), grid_m=0.3), PROFILES)[1] == []


@pytest.mark.parametrize(
    ("box", "warned"),
    [
        ((3.0, 2.0, 0.25), False),  # what gets drawn: decision 0016
        ((3.0, 3.0, 0.25), False),
        ((3.0, 1.5, 0.25), True),
        ((2.0, 3.0, 0.25), True),  # asked for tall, the spike got 0.94 at best
        ((3.0, 0.25, 3.0), False),  # a floor tile: flat, so the wall's rule says nothing
    ],
)
def test_a_box_unlike_what_gets_drawn_is_warned_about(box: tuple, warned: bool) -> None:
    parsed, errors = parse_plan(plan(wall(*box), grid_m=0.5), PROFILES)
    assert errors == []
    assert bool(plan_warnings(parsed)) is warned


def test_a_part_without_a_box_is_never_warned_about() -> None:
    assert plan_warnings(parse_plan(plan(), PROFILES)[0]) == []


def test_the_fallback_needs_a_person_before_it_is_valid() -> None:
    fallback = fallback_plan("a ship", 4.0, "vehicle")
    assert fallback["parts"][0]["prompt"] == "a ship"
    _, errors = parse_plan(fallback, ("vehicle",))
    assert errors == [f"the style must be one phrase of at most {200} characters"]


# --- the form ---------------------------------------------------------------------


def row(i: int = 0, **values: str) -> dict[str, str]:
    fields = {"name": "Hull", "prompt": "the hull", "size": "2", "profile": "prop", "count": "1",
              "pivot-x": "mid", "pivot-y": "min", "pivot-z": "mid", "width": "", "height": "", "depth": "",
              "placements": "", **values}
    return {f"part-{i}-{key}": value for key, value in fields.items()}


def test_the_form_makes_a_valid_plan() -> None:
    raw = plan_from_form({"style": "white", "grid_m": "", **row(0), **row(1, name="Fin", count="2")})
    parsed, errors = parse_plan(raw, PROFILES)
    assert errors == []
    assert [(p.name, p.count) for p in parsed.parts] == [("Hull", 1), ("Fin", 2)]
    assert parsed.grid_m is None


def test_an_empty_row_is_not_a_part() -> None:
    raw = plan_from_form({"style": "s", **row(0), **row(1, name="", prompt=" ", size="", profile="")})
    assert [p["name"] for p in raw["parts"]] == ["Hull"]


def test_a_part_ticked_remove_is_dropped() -> None:
    raw = plan_from_form({"style": "s", **row(0), **row(1, name="Fin", remove="1")})
    assert [p["name"] for p in raw["parts"]] == ["Hull"]


def test_rows_keep_their_table_order() -> None:
    raw = plan_from_form({"style": "s", **row(10, name="Ten"), **row(2, name="Two")})
    assert [p["name"] for p in raw["parts"]] == ["Two", "Ten"]


def test_what_was_typed_stays_for_the_table_and_is_named_as_wrong() -> None:
    raw = plan_from_form({"style": "s", **row(0, size="big", count="four", placements="near the top")})
    assert raw["parts"][0]["size_m"] == "big"
    assert raw["parts"][0]["count"] == "four"
    assert raw["parts"][0]["placements"] == "near the top"
    _, errors = parse_plan(raw, PROFILES)
    assert len(errors) == 3


def test_an_empty_box_is_no_box_and_a_part_filled_box_is_refused() -> None:
    assert plan_from_form({"style": "s", **row(0)})["parts"][0]["box_m"] is None
    raw = plan_from_form({"style": "s", "grid_m": "0.5", **row(0, width="3", height="", depth="")})
    assert any("width, height and depth" in error for error in parse_plan(raw, PROFILES)[1])


def test_placements_round_trip_through_their_text() -> None:
    placements = placements_from_text("1 0 -2; 3 0.5 0 90")
    assert placements == [{"x": 1, "y": 0, "z": -2, "turn": 0}, {"x": 3, "y": 0.5, "z": 0, "turn": 90}]
    assert placements_to_text(placements) == "1 0 -2; 3 0.5 0 90"
    assert placements_from_text("") == []
    assert placements_from_text("1 2") == "1 2"
    assert placements_to_text("1 2") == "1 2"
    assert placements_to_text(None) == ""


# --- the planner ------------------------------------------------------------------


def profile(name: str) -> Profile:
    return Profile(name=name, description=f"{name} rules", up_axis="+Y", forward_axis="+Z", origin="base_center",
                   max_triangles=1000, max_texture_size=1024, max_file_bytes=1000)


class FakeBackend:
    spec = ModelSpec(key="m", backend="anthropic", model="claude-x")

    def __init__(self, reply: dict | Exception) -> None:
        self.reply = reply
        self.calls: list[tuple] = []

    def complete(self, system, content, schema, *, max_tokens, timeout) -> Reply:
        self.calls.append((system, content, schema))
        if isinstance(self.reply, Exception):
            raise self.reply
        return Reply(self.reply, Usage("claude-x", 100, 50))


PROFILE_OBJECTS = [profile("prop"), profile("vehicle")]


def test_the_planner_sends_the_prompt_size_and_image() -> None:
    backend = FakeBackend(plan())
    draft = KitPlanner(backend, "split it: {profiles}", "v1").plan("a ship", 4.0, Path("anchor.png"), PROFILE_OBJECTS)
    assert draft.plan.parts[0].key == "thruster"
    assert draft.usage == Usage("claude-x", 100, 50)
    system, content, schema = backend.calls[0]
    assert "- prop: prop rules" in system
    assert "a ship" in content[0] and "4 m" in content[0]
    assert content[1] == Image(Path("anchor.png"))
    assert schema["properties"]["parts"]["items"]["properties"]["profile"]["enum"] == ["prop", "vehicle"]


def test_an_unusable_draft_is_an_error_and_was_charged() -> None:
    planner = KitPlanner(FakeBackend(plan(part(count=0))), "t", "v1")
    with pytest.raises(PlannerError, match="count must be") as caught:
        planner.plan("a ship", 4.0, Path("a.png"), PROFILE_OBJECTS)
    assert caught.value.billed
    assert caught.value.usage == Usage("claude-x", 100, 50)


def test_a_failed_call_is_passed_on_as_it_was_billed() -> None:
    planner = KitPlanner(FakeBackend(LlmError("down")), "t", "v1")
    with pytest.raises(PlannerError, match="down") as caught:
        planner.plan("a ship", 4.0, Path("a.png"), PROFILE_OBJECTS)
    assert not caught.value.billed


def test_the_shipped_prompt_names_the_profiles() -> None:
    from assetpipe.llm.config import load_models

    role, spec = load_models().role("kit_planner")
    assert "{profiles}" in role.prompt_text
    assert spec.price is not None
    assert "- prop: prop rules" in system_prompt(role.prompt_text, PROFILE_OBJECTS)


def test_the_schema_allows_no_extra_fields() -> None:
    schema = reply_schema(PROFILE_OBJECTS)
    item = schema["properties"]["parts"]["items"]
    assert schema["additionalProperties"] is False
    assert item["additionalProperties"] is False
    assert set(item["required"]) == set(item["properties"])
