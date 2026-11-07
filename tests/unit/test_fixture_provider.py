"""LocalFixtureProvider, mostly against a tiny fake fixtures folder.

The provider only copies files and compares bytes, so the fakes don't need to
be real GLBs or PNGs. One test at the end reads the real fixtures/ folder,
because only real data catches a wrong folder name.
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import pytest

from assetpipe.config import PROJECT_ROOT
from assetpipe.providers.base import MeshParams, ProviderError
from assetpipe.providers.fixture import LocalFixtureProvider

NAMES = ("cannon-mobile", "ship-pirate-medium", "tree-park-pine-large")
PARAMS = MeshParams(seed=1)


def make_fixtures(root: Path, *, generated: bool = True) -> Path:
    for name in NAMES:
        for folder, suffix, content in (
            ("source", ".glb", f"clean {name}"),
            ("images", ".png", f"preview {name}"),
            ("generated", ".glb", f"dirty {name}"),
        ):
            if folder == "generated" and not generated:
                continue
            path = root / folder / f"{name}{suffix}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
    return root


@pytest.fixture
def fixtures(tmp_path: Path) -> Path:
    return make_fixtures(tmp_path / "fixtures")


def preview(fixtures: Path, name: str) -> bytes:
    return (fixtures / "images" / f"{name}.png").read_bytes()


# --- concepts ------------------------------------------------------------------


def test_same_prompt_and_seed_give_the_same_candidates(fixtures: Path, tmp_path: Path) -> None:
    provider = LocalFixtureProvider(fixtures)
    first = provider.generate_concepts("an old relic", 3, seed=7, out_dir=tmp_path / "a")
    second = provider.generate_concepts("an old relic", 3, seed=7, out_dir=tmp_path / "b")
    assert [c.path.read_bytes() for c in first] == [c.path.read_bytes() for c in second]


def test_each_candidate_gets_its_own_seed(fixtures: Path, tmp_path: Path) -> None:
    concepts = LocalFixtureProvider(fixtures).generate_concepts("x", 4, seed=100, out_dir=tmp_path)
    assert [c.seed for c in concepts] == [100, 101, 102, 103]


def test_asset_named_in_the_prompt_comes_first(fixtures: Path, tmp_path: Path) -> None:
    concepts = LocalFixtureProvider(fixtures).generate_concepts(
        "a rusty cannon on wheels", 3, seed=1, out_dir=tmp_path
    )
    assert concepts[0].path.read_bytes() == preview(fixtures, "cannon-mobile")
    # The other candidates are the other assets: a real choice at the gate.
    assert len({c.path.read_bytes() for c in concepts}) == 3


def test_more_candidates_than_assets_wraps_around(fixtures: Path, tmp_path: Path) -> None:
    concepts = LocalFixtureProvider(fixtures).generate_concepts("x", 5, seed=1, out_dir=tmp_path)
    assert len(concepts) == 5
    assert all(c.path.parent == tmp_path for c in concepts)


# --- meshes --------------------------------------------------------------------


def test_mesh_is_found_from_a_renamed_copy_of_its_image(fixtures: Path, tmp_path: Path) -> None:
    provider = LocalFixtureProvider(fixtures)
    chosen = tmp_path / "gate" / "whatever-the-gate-called-it.png"
    chosen.parent.mkdir()
    shutil.copyfile(fixtures / "images" / "ship-pirate-medium.png", chosen)

    raw = provider.generate_mesh(chosen, PARAMS, out_dir=tmp_path / "work")

    assert raw.path.parent == tmp_path / "work"
    assert raw.path.read_text() == "dirty ship-pirate-medium"  # the defective mesh, not the clean one
    assert raw.gpu_seconds == 0.0
    assert raw.settings == {}  # no setting asked for: none reported


def test_a_mesh_reports_the_setting_it_was_asked_for(fixtures: Path, tmp_path: Path) -> None:
    # Ignored, but reported: a study can be rehearsed offline
    raw = LocalFixtureProvider(fixtures).generate_mesh(
        fixtures / "images" / "cannon-mobile.png", MeshParams(seed=1, pipeline_type="1024"), tmp_path / "work"
    )
    assert raw.settings == {"pipeline_type": "1024"}


@pytest.mark.parametrize(
    ("sidecar", "expected"),
    [
        ('{"up_axis": "-Z"}', "-Z"),
        (None, None),  # no sidecar: unknown, so the gate asks
        ('{"up_axis": "sideways"}', None),  # not an axis: treated as unknown
        ("not json", None),
    ],
)
def test_up_axis_comes_from_dirty_pys_sidecar(
    fixtures: Path, tmp_path: Path, sidecar: str | None, expected: str | None
) -> None:
    if sidecar is not None:
        (fixtures / "generated" / "cannon-mobile.json").write_text(sidecar)
    raw = LocalFixtureProvider(fixtures).generate_mesh(
        fixtures / "images" / "cannon-mobile.png", PARAMS, tmp_path / "w"
    )
    assert raw.up_axis == expected


def test_missing_generated_mesh_points_at_dirty_py(tmp_path: Path) -> None:
    fixtures = make_fixtures(tmp_path / "fixtures", generated=False)
    provider = LocalFixtureProvider(fixtures)
    with pytest.raises(ProviderError, match="dirty.py"):
        provider.generate_mesh(fixtures / "images" / "cannon-mobile.png", PARAMS, tmp_path / "w")


def test_any_other_image_gets_a_fixture_picked_by_its_content(fixtures: Path, tmp_path: Path) -> None:
    """Your own uploaded image (decision 0015) runs offline: the same image
    always gets the same fixture mesh."""
    provider = LocalFixtureProvider(fixtures)
    stranger = tmp_path / "stranger.png"
    stranger.write_text("not a fixture")
    first = provider.generate_mesh(stranger, PARAMS, tmp_path / "a")
    again = provider.generate_mesh(stranger, PARAMS, tmp_path / "b")
    assert first.path.read_bytes() == again.path.read_bytes()


# --- simulation ----------------------------------------------------------------


def test_failure_rate_one_always_fails_and_zero_never_does(fixtures: Path, tmp_path: Path) -> None:
    always = LocalFixtureProvider(fixtures, failure_rate=1.0, rng=random.Random(0))
    never = LocalFixtureProvider(fixtures, failure_rate=0.0, rng=random.Random(0))
    for i in range(20):
        with pytest.raises(ProviderError, match="simulated"):
            always.generate_concepts("x", 1, seed=i, out_dir=tmp_path)
        never.generate_concepts("x", 1, seed=i, out_dir=tmp_path)


def test_max_concepts_is_the_number_of_distinct_images(fixtures: Path, tmp_path: Path) -> None:
    provider = LocalFixtureProvider(fixtures)
    limit = provider.capabilities().max_concepts
    assert limit == len(NAMES)
    concepts = provider.generate_concepts("x", limit, seed=3, out_dir=tmp_path)
    assert len({c.path.read_bytes() for c in concepts}) == limit


def test_no_assets_is_reported_as_missing_data_not_a_bad_argument(tmp_path: Path) -> None:
    empty = LocalFixtureProvider(tmp_path / "nothing-here")
    assert empty.capabilities().max_concepts == 0
    with pytest.raises(ProviderError, match="no fixture assets"):
        empty.generate_concepts("x", 0, seed=1, out_dir=tmp_path)


@pytest.mark.parametrize("kwargs", [{"latency": -1.0}, {"failure_rate": 1.5}])
def test_invalid_settings_are_rejected(fixtures: Path, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        LocalFixtureProvider(fixtures, **kwargs)


# --- provenance and health ------------------------------------------------------


def test_model_version_tracks_inputs_not_generated_outputs(tmp_path: Path) -> None:
    fixtures = make_fixtures(tmp_path / "fixtures", generated=False)
    before = LocalFixtureProvider(fixtures).model_version
    assert before.startswith("fixture-")

    make_fixtures(fixtures)  # dirty.py's output appears
    assert LocalFixtureProvider(fixtures).model_version == before

    (fixtures / "source" / "cannon-mobile.glb").write_text("edited")
    assert LocalFixtureProvider(fixtures).model_version != before


def test_health_names_what_is_missing(tmp_path: Path) -> None:
    empty = LocalFixtureProvider(tmp_path / "nothing-here").health()
    assert not empty.ok and "no fixture assets" in empty.detail

    ungenerated = LocalFixtureProvider(make_fixtures(tmp_path / "f", generated=False)).health()
    assert not ungenerated.ok
    assert all(name in ungenerated.detail for name in NAMES)

    ready = LocalFixtureProvider(make_fixtures(tmp_path / "g")).health()
    assert ready.ok and ready.detail == "3 assets"


# --- the real fixtures -----------------------------------------------------------


def test_real_fixtures_offer_every_committed_asset(tmp_path: Path) -> None:
    """Needs no generated meshes: concepts come straight from images/."""
    real = PROJECT_ROOT / "fixtures"
    # A fixture is a mesh with a preview of the same name; a mesh without one
    # (the ship, the truck's cargo) is kept for reference and not served.
    names = sorted(
        p.stem for p in (real / "source").glob("*.glb") if (real / "images" / f"{p.stem}.png").exists()
    )
    assert names, "no fixtures committed"

    concepts = LocalFixtureProvider(real).generate_concepts("x", len(names), seed=0, out_dir=tmp_path)
    served = sorted(c.path.read_bytes() for c in concepts)
    expected = sorted((real / "images" / f"{n}.png").read_bytes() for n in names)
    assert served == expected
