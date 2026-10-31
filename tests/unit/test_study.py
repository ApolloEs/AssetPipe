"""Studies without a database: the file, the keys, the command line, and the page's comparisons."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from assetpipe.config import PROJECT_ROOT
from assetpipe.study import (
    StudyError,
    StudyKey,
    job_key,
    key_prefix,
    load_study,
    parse_key,
    parse_study,
    submissions,
)
from assetpipe.study.__main__ import submit
from assetpipe.web.studies import compare, compare_picks, summarise

VALID = {
    "name": "resolution",
    "provider": "trellis2",
    "variants": {"512": {"pipeline_type": "512"}, "1024_cascade": {"pipeline_type": "1024_cascade"}},
    "prompts": [
        {"prompt": "a wooden chair", "profile": "prop", "size": 0.95, "seed": 11},
        {"prompt": "a small fern", "profile": "foliage", "size": 0.5, "seed": 12},
    ],
}


def test_the_committed_resolution_study_loads_and_checks() -> None:
    study = load_study(PROJECT_ROOT / "studies" / "resolution.yaml")
    assert list(study.variants) == ["512", "1024", "1024_cascade"]
    assert len(study.prompts) == 6
    assert len({p.seed for p in study.prompts}) == 6
    assert {p.profile for p in study.prompts} == {"prop", "foliage"}
    assert len(submissions(study)) == 18


def test_every_variant_of_a_row_shares_its_seed_and_differs_only_in_its_setting() -> None:
    jobs = submissions(parse_study(VALID))
    assert [(k.row, k.variant) for k, _ in jobs] == [(1, "512"), (1, "1024_cascade"), (2, "512"), (2, "1024_cascade")]
    first, second = jobs[0][1], jobs[1][1]
    assert first["idempotency_key"] == "study:resolution:trellis2:1:512"
    assert {k: v for k, v in first.items() if first[k] != second[k]} == {
        "idempotency_key": "study:resolution:trellis2:1:512", "generation": {"pipeline_type": "512"},
    }
    assert (first["seed"], first["mode"], first["declared_size_meters"]) == (11, "single", 0.95)


def test_a_rehearsal_swaps_the_provider_and_so_the_keys() -> None:
    (key, body), *_ = submissions(parse_study(VALID), "fixture")
    assert key == StudyKey("resolution", "fixture", 1, "512")
    assert (body["provider"], body["idempotency_key"]) == ("fixture", "study:resolution:fixture:1:512")


def test_settings_a_provider_cannot_take_are_refused_before_anything_is_sent() -> None:
    study = parse_study({**VALID, "variants": {"fine": {"pipeline_type": "1536"}}})
    with pytest.raises(StudyError, match="variant 'fine': generation pipeline_type must be one of"):
        submissions(study)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"name": "Resolution Study"}, "name must be"),
        ({"name": "a:b"}, "name must be"),
        ({"provider": None}, "provider must be"),
        ({"mode": "kit"}, "mode must be one of"),
        ({"variants": {}}, "variants must map"),
        ({"variants": {512: {"pipeline_type": "512"}}}, "quote numbers"),  # a bare 512 is a number
        ({"variants": {"a:b": {}}}, "variant 'a:b'"),
        ({"prompts": []}, "prompts must be a list"),
        ({"prompts": [{"prompt": "x", "profile": "prop", "size": 1}]}, "prompt 1: seed must be"),
        ({"prompts": [{"prompt": " ", "profile": "prop", "size": 0, "seed": 1}]}, "prompt 1: prompt is required"),
    ],
)
def test_malformed_studies_are_refused(change: dict, message: str) -> None:
    with pytest.raises(StudyError, match=message):
        parse_study({**VALID, **change})


def test_keys_round_trip_and_other_jobs_are_not_in_any_study() -> None:
    key = job_key("resolution", "trellis2", 3, "1024_cascade")
    assert parse_key(key) == StudyKey("resolution", "trellis2", 3, "1024_cascade")
    assert key.startswith(key_prefix("resolution", "trellis2")) and key.startswith(key_prefix("resolution"))
    for other in ("3f2a6c1e-0b9d-4c1e-9d55-2f6f1d8c1a77", "study:resolution:trellis2:x:512",
                  "study:resolution:trellis2:1", "batch:resolution:trellis2:1:512"):
        assert parse_key(other) is None


# --- the command line ------------------------------------------------------------


@pytest.fixture
def study_file(tmp_path: Path) -> Path:
    import yaml

    path = tmp_path / "resolution.yaml"
    path.write_text(yaml.safe_dump(VALID, sort_keys=False), encoding="utf-8")  # the variants' order matters
    return path


def test_submit_posts_every_job_and_names_the_page(study_file: Path) -> None:
    sent = []

    def post(url, body):
        sent.append((url, body))
        return (201 if len(sent) < 4 else 200), {"id": f"job-{len(sent)}"}

    out = io.StringIO()
    assert submit(study_file, None, "http://web:8000/", False, post=post, out=out) == 0
    assert [url for url, _ in sent] == ["http://web:8000/assets"] * 4
    assert [body["idempotency_key"] for _, body in sent][-1] == "study:resolution:trellis2:2:1024_cascade"
    text = out.getvalue()
    assert "already submitted: job-4" in text
    assert "http://web:8000/studies/resolution?provider=trellis2" in text


def test_a_conflict_is_reported_and_fails_the_run(study_file: Path) -> None:
    out = io.StringIO()
    post = lambda url, body: (409, {"errors": ["idempotency_key was already used for a different request"]})
    assert submit(study_file, "fixture", "http://web", False, post=post, out=out) == 1
    assert "CONFLICT" in out.getvalue() and "study:resolution:fixture:" in out.getvalue()


def test_a_dry_run_sends_nothing(study_file: Path) -> None:
    def post(url, body):
        raise AssertionError("a dry run must not post")

    out = io.StringIO()
    assert submit(study_file, None, "http://web", True, post=post, out=out) == 0
    assert out.getvalue().count('"idempotency_key"') == 4


def test_a_bad_file_is_reported_without_posting(tmp_path: Path) -> None:
    out = io.StringIO()
    assert submit(tmp_path / "missing.yaml", None, "http://web", False, out=out) == 1
    assert "no study file" in out.getvalue()


# --- the page's comparisons -------------------------------------------------------


def write_png(path: Path, colour: tuple[int, int, int], size: int = 16) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (size, size), colour).save(path)
    return path.name


def test_picks_are_identical_near_identical_or_different(tmp_path: Path) -> None:
    a = write_png(tmp_path / "a.png", (120, 80, 40))
    a_again = write_png(tmp_path / "a2.png", (120, 80, 40))
    near = write_png(tmp_path / "near.png", (120, 80, 41))  # a third of a level on average
    other = write_png(tmp_path / "other.png", (10, 200, 40))
    assert compare_picks([a, a_again], tmp_path) == "identical"
    assert compare_picks([a, near], tmp_path) == "near-identical"
    assert compare_picks([a, near, other], tmp_path) == "differs"
    assert compare_picks([a, write_png(tmp_path / "big.png", (120, 80, 40), 32)], tmp_path) == "differs"
    assert compare_picks([a, None], tmp_path) == "waiting"
    assert compare_picks([a, "gone.png"], tmp_path) == "waiting"


@pytest.mark.parametrize(
    ("base", "value", "kind", "shown"),
    [
        (40.0, 96.0, "ratio", "×2.4"),
        (190, 12, "difference", "-178"),
        (8, 10, "difference", "+2"),
        (0.30, 0.42, "points", "+12 pts"),
        (0, 5.0, "ratio", None),  # no ratio to nothing
        (None, 5.0, "ratio", None),
        (5.0, None, "difference", None),
    ],
)
def test_compare(base, value, kind, shown) -> None:
    assert compare(base, value, kind) == shown


def test_the_summary_takes_medians_per_profile_and_variant() -> None:
    def cell(seconds, edges):
        return {"mesh_seconds": seconds, "mesh_usd": None, "sampled_faces": None, "peak_vram_gb": None,
                "open_edges": edges, "components": None, "texture_used": None, "bytes": None}

    rows = [
        {"profile": "prop", "cells": {"512": cell(40, 10), "1024": cell(100, 4)}},
        {"profile": "prop", "cells": {"512": cell(60, 30), "1024": cell(140, None)}},
        {"profile": "foliage", "cells": {"512": cell(30, 190)}},
    ]
    foliage, prop = summarise(rows, ["512", "1024"])
    assert (foliage["profile"], prop["profile"], prop["prompts"]) == ("foliage", "prop", 2)
    medians = {m["key"]: m["medians"] for m in prop["metrics"]}
    assert medians["mesh_seconds"] == {"512": 50, "1024": 120}
    assert medians["open_edges"] == {"512": 20, "1024": 4}  # only the prompts that have it
    assert {m["key"]: m["medians"] for m in foliage["metrics"]}["mesh_seconds"] == {"512": 30, "1024": None}
