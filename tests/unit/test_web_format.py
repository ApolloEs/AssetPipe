"""Template filters and the dashboard's reporting rule, without a database."""

from __future__ import annotations

from decimal import Decimal

import pytest

from assetpipe.web.dashboard import MIN_REPORTED, Rate
from assetpipe.web.format import clause_detail, filesize, made_with, slug, thousands, tone


@pytest.mark.parametrize(
    ("n", "shown"),
    [
        (None, "–"),
        (0, "0 B"),
        (999, "999 B"),
        (1000, "1.0 KB"),
        (317_412, "317 KB"),
        (4_400_000, "4.4 MB"),
        (2_500_000_000, "2.5 GB"),
        (7_000_000_000_000, "7000 GB"),  # the largest unit, never an overflow
    ],
)
def test_filesize(n: int | None, shown: str) -> None:
    assert filesize(n) == shown


@pytest.mark.parametrize(
    ("prompt", "name"),
    [
        ("A rusty cannon!", "a-rusty-cannon"),
        ("  Café  table ", "cafe-table"),
        ("../../etc/passwd", "etc-passwd"),  # never a path
        ("!!!", "asset"),  # never empty
        ("x" * 100, "x" * 60),
    ],
)
def test_slug(prompt: str, name: str) -> None:
    assert slug(prompt) == name


def test_slug_does_not_end_on_a_dash_when_cut() -> None:
    assert slug("word " * 30, max_length=12) == "word-word-wo"
    assert not slug("abcdefghijk lmnop", max_length=12).endswith("-")


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("DONE", "good"), ("CATALOGED", "good"), ("alive", "good"),
        ("QUARANTINED", "attention"), ("presumed dead", "attention"), ("ASSET_REVIEW", "attention"),
        ("FAILED", "bad"), ("dead", "bad"), ("KILLED", "bad"),
        ("QUEUED", "neutral"), ("stopped", "neutral"), (None, "neutral"),
    ],
)
def test_tone(status: str | None, expected: str) -> None:
    assert tone(status) == expected


def test_clause_detail_hides_bookkeeping_and_keeps_why() -> None:
    items = clause_detail(
        {
            "title": "manifold",
            "profile_fingerprint": "abc123",
            "edges_shared_by_3_or_more": 4,
            "relaxed_by_profile": "foliage",
        }
    )
    assert items == [("edges shared by 3 or more", "4"), ("relaxed by profile", "foliage")]


def test_clause_detail_shortens_long_values() -> None:
    [(label, value)] = clause_detail({"messages": [{"message": "x" * 500}]})
    assert label == "messages"
    assert len(value) == 120 and value.endswith("…")


def test_clause_detail_of_nothing() -> None:
    assert clause_detail(None) == []
    assert clause_detail({}) == []


def test_thousands() -> None:
    assert thousands(197001) == "197,001"
    assert thousands(Decimal("12.25")) == "12.2"  # sums of numeric come back as Decimal
    assert thousands(Decimal("3")) == "3"
    assert thousands(None) == "–"


def test_a_rate_is_withheld_below_the_reporting_floor() -> None:
    assert Rate(hits=29, n=MIN_REPORTED - 1).percent is None
    assert Rate(hits=24, n=MIN_REPORTED).percent == pytest.approx(80.0)
    assert Rate(hits=0, n=0).percent is None  # no division by zero


@pytest.mark.parametrize(
    ("record", "shown"),
    [
        (None, "not recorded"),  # a mesh from before migration 0011
        ({"pipeline_type": "512", "source": "profile"}, "512 (the profile's setting)"),
        ({"pipeline_type": "1024_cascade", "source": "job", "sampled_faces": 3_212_000, "peak_vram_gb": 14.06},
         "1024_cascade (the job's setting) · 3.2M faces sampled · 14.1 GB VRAM"),
        ({"pipeline_type": "1024", "source": "gate", "sampled_faces": 640_123},
         "1024 (asked at the asset gate) · 640,123 faces sampled"),
        ({"source": "default", "seed": 7}, "the provider's default"),  # the fixture, asked for nothing
    ],
)
def test_made_with(record: dict | None, shown: str) -> None:
    assert made_with(record) == shown
