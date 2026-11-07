"""Batches without a database: parsing lines and CSV, merging defaults, validating (decision 0013)."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from assetpipe import batches
from assetpipe.batches import Line, line_body, parse_csv, parse_text
from assetpipe.config import PROJECT_ROOT
from assetpipe.providers.base import ProviderCapabilities
from assetpipe.web.gates import focus_on, place

PROFILES = PROJECT_ROOT / "profiles"


class TextProvider:
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(text_conditioning=True, pbr_output=False, poly_target=False,
                                    multi_view_input=False, max_concepts=4)


PROVIDERS = {"fixture": TextProvider()}


def check(body: dict, **kwargs):
    return batches.validate(body, PROVIDERS, PROFILES, **kwargs)


def body(**changes) -> dict:
    base = {"idempotency_key": "b1", "defaults": {"mode": "single", "declared_size_meters": 1.0},
            "text": "a teapot\n0.5; a barrel"}
    base.update(changes)
    return base


# --- lines of text --------------------------------------------------------------------


def test_a_line_may_give_its_size_first() -> None:
    lines, errors = parse_text("0.25; a ceramic teapot\na wooden barrel")
    assert errors == []
    assert lines == [Line(1, "a ceramic teapot", size=0.25), Line(2, "a wooden barrel")]


def test_a_semicolon_inside_a_prompt_is_kept() -> None:
    lines, _ = parse_text("three-legged stool; oak, worn\n1.5; a cart; two wheels")
    assert [(l.prompt, l.size) for l in lines] == [("three-legged stool; oak, worn", None),
                                                  ("a cart; two wheels", 1.5)]


def test_blank_and_comment_lines_are_skipped_but_keep_their_numbers() -> None:
    lines, _ = parse_text("# props\n\n  a crate  \n# more\na lamp")
    assert [(l.number, l.prompt) for l in lines] == [(3, "a crate"), (5, "a lamp")]


def test_a_size_with_no_prompt_is_an_error() -> None:
    lines, errors = parse_text("0.4;   \na crate")
    assert [l.prompt for l in lines] == ["a crate"]
    assert errors == ["line 1: no prompt after the size"]


def test_a_non_finite_number_is_not_a_size() -> None:
    lines, _ = parse_text("nan; a crate\ninf; a lamp")
    assert [(l.prompt, l.size) for l in lines] == [("nan; a crate", None), ("inf; a lamp", None)]


# --- CSV ------------------------------------------------------------------------------


def test_csv_columns_override_the_defaults() -> None:
    lines, errors = parse_csv("prompt,size,profile,seed\na fern,0.4,foliage,7\n\"a crate, oak\",,,\n")
    assert errors == []
    assert lines == [Line(2, "a fern", size=0.4, profile="foliage", seed=7), Line(3, "a crate, oak")]


def test_csv_needs_a_prompt_column() -> None:
    assert parse_csv("size\n0.4\n") == ([], ["the CSV needs a header row with a prompt column "
                                             "(and optionally size, profile, seed)"])


def test_csv_refuses_unknown_and_repeated_columns() -> None:
    _, errors = parse_csv("prompt,colour\na crate,red\n")
    assert errors and "unknown CSV column(s): colour" in errors[0]
    assert parse_csv("prompt,prompt\na,b\n")[1] == ["a CSV column is named twice"]


def test_csv_cells_that_do_not_parse_stay_text_for_validate_to_report() -> None:
    lines, _ = parse_csv("prompt,size,seed\na crate,big,seven\n")
    assert (lines[0].size, lines[0].seed) == ("big", "seven")


def test_csv_rows_with_no_prompt_or_too_many_cells_are_errors() -> None:
    _, errors = parse_csv("prompt,size\n,0.4\na,1,extra\n")
    assert errors == ["line 2: no prompt", "line 3: 3 cells, the header has 2"]


def test_an_empty_csv_is_refused() -> None:
    assert parse_csv("\n\n") == ([], ["the CSV is empty"])


# --- merging the defaults --------------------------------------------------------------


def test_a_lines_own_values_win_over_the_defaults() -> None:
    defaults = {"mode": "single", "profile": "prop", "declared_size_meters": 1.0,
                "gate_mode": "suggest", "provider": "fixture", "generation": {"pipeline_type": "512"}}
    got = line_body(Line(4, "a fern", size=0.3, profile="foliage", seed=9), defaults, "k")
    assert got == {"prompt": "a fern", "idempotency_key": "k:4", "mode": "single", "profile": "foliage",
                   "declared_size_meters": 0.3, "provider": "fixture", "gate_mode": "suggest",
                   "generation": {"pipeline_type": "512"}, "seed": 9}


def test_without_values_a_line_takes_the_defaults_and_no_seed() -> None:
    got = line_body(Line(1, "a crate"), {"mode": "unspecified", "declared_size_meters": 2.0}, "k")
    assert got == {"prompt": "a crate", "idempotency_key": "k:1", "mode": "unspecified", "profile": None,
                   "declared_size_meters": 2.0}


# --- validating -------------------------------------------------------------------------


def test_a_valid_batch_has_one_job_per_line_in_order() -> None:
    batch, errors = check(body(name="  props  "))
    assert errors == []
    assert batch.name == "props"
    assert [(j["prompt"], j["declared_size_meters"], j["idempotency_key"]) for j in batch.jobs] == [
        ("a teapot", 1.0, "b1:1"), ("a barrel", 0.5, "b1:2")]


def test_errors_name_their_line() -> None:
    batch, errors = check(body(defaults={"mode": "single"}, text="0.5; a barrel\na teapot\n2; a lamp"))
    assert batch is None
    assert errors == ["line 2: declared_size_meters is required: a number of meters"]


def test_an_error_every_line_shares_is_said_once() -> None:
    _, errors = check(body(defaults={"mode": "kit", "declared_size_meters": 1.0}, text="a\nb\nc"))
    assert errors == ["every line: kit mode is not available yet, submit as single or unspecified"]


def test_a_lines_profile_is_checked_like_a_single_jobs() -> None:
    _, errors = check(body(text=None, csv="prompt,profile\na fern,foliage\na crate,nonsense\n"))
    assert len(errors) == 1 and errors[0].startswith("line 3: ")


def test_the_prompts_come_from_exactly_one_source() -> None:
    assert check(body(lines=[{"prompt": "x"}]))[1] == ["give the prompts once: as lines, text or csv"]
    assert check(body(text=None))[1] == ["give the prompts once: as lines, text or csv"]


def test_json_lines_are_objects_with_known_fields() -> None:
    batch, errors = check(body(text=None, lines=[{"prompt": "a crate", "declared_size_meters": 0.6, "seed": 3}]))
    assert errors == [] and (batch.jobs[0]["seed"], batch.jobs[0]["declared_size_meters"]) == (3, 0.6)
    _, errors = check(body(text=None, lines=["a crate", {"prompt": "x", "colour": "red"}]))
    assert errors == ["line 1: must be an object with a prompt", "line 2: unknown field(s) colour"]


def test_a_batch_needs_a_key_prompts_and_known_defaults() -> None:
    _, errors = check(body(idempotency_key="", text="# nothing\n", defaults={"colour": "red"}))
    assert "idempotency_key is required" in errors
    assert any(e.startswith("unknown default(s): colour") for e in errors)
    assert check(body(text="# only a comment"))[1] == ["the batch has no prompts"]


def test_the_key_leaves_room_for_the_line_number() -> None:
    _, errors = check(body(idempotency_key="k" * (batches.MAX_BATCH_KEY + 1)))
    assert errors == [f"idempotency_key must be at most {batches.MAX_BATCH_KEY} characters"]


def test_a_batch_has_at_most_max_lines() -> None:
    text = "\n".join(f"crate {i}" for i in range(batches.MAX_BATCH_LINES + 1))
    _, errors = check(body(text=text))
    assert errors == [f"a batch has at most {batches.MAX_BATCH_LINES} prompts, "
                      f"this one has {batches.MAX_BATCH_LINES + 1}"]


def test_the_gate_mode_must_be_one_the_judges_offer() -> None:
    _, errors = check(body(defaults={"mode": "single", "declared_size_meters": 1, "gate_mode": "suggest"}))
    assert errors and errors[0].startswith("every line: gate_mode must be one of manual")
    batch, errors = check(body(defaults={"mode": "single", "declared_size_meters": 1, "gate_mode": "suggest"}),
                          gate_modes=("manual", "suggest"))
    assert errors == [] and {j["gate_mode"] for j in batch.jobs} == {"suggest"}


# --- where a batch's job stands ----------------------------------------------------------


@pytest.mark.parametrize(("status", "parts", "state"), [
    ("QUEUED", [], "running"),
    ("CONCEPT_REVIEW", [], "at_gate"),
    ("IN_PROGRESS", ["GENERATING"], "running"),
    ("IN_PROGRESS", ["ASSET_REVIEW"], "at_gate"),
    ("IN_PROGRESS", ["PROCESSING"], "running"),
    ("DONE", ["CATALOGED"], "done"),
    ("DONE", ["QUARANTINED"], "stopped"),
    ("DONE", ["REJECTED"], "stopped"),
    ("KILLED", [], "stopped"),
    ("FAILED", ["FAILED"], "stopped"),
])
def test_job_state(status: str, parts: list[str], state: str) -> None:
    assert batches.job_state(status, parts) == state


def test_progress_counts_every_bucket() -> None:
    jobs = [SimpleNamespace(status="DONE", parts=["CATALOGED"]), SimpleNamespace(status="QUEUED", parts=[])]
    assert batches.progress(jobs) == {"done": 1, "at_gate": 0, "running": 1, "stopped": 0}


# --- the review queue's place --------------------------------------------------------------


def test_the_queue_shows_the_item_asked_for_or_the_oldest() -> None:
    a, b, c = uuid4(), uuid4(), uuid4()
    assert place([a, b, c], b) == 1
    assert place([a, b, c], uuid4()) == 0  # decided since: the oldest still waiting
    assert place([a, b, c], None) == 0


def test_the_queue_wraps_around() -> None:
    a, b, c = uuid4(), uuid4(), uuid4()
    assert focus_on([a, b, c], a) == (0, c, b)
    assert focus_on([a, b, c], c) == (2, b, a)
    assert focus_on([a], a) == (0, a, a)
