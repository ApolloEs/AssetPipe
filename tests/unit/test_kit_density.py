"""One texture detail for a kit: each part's texture sized to its size."""

from __future__ import annotations

import dataclasses

import pytest

from assetpipe.config import PROJECT_ROOT
from assetpipe.contract.profile import load_profile
from assetpipe.kits.density import kit_density, kit_texture_size

PROP = load_profile("prop", PROJECT_ROOT / "profiles")  # 1024 px, at most 2048, three levels
VEHICLE = load_profile("vehicle", PROJECT_ROOT / "profiles")  # 2048 px, at most 4096, four levels


def test_the_kits_density_is_the_median_of_its_parts() -> None:
    # 2048/2 = 1024, 1024/0.8 = 1280, 1024/0.5 = 2048 px per metre
    assert kit_density([(VEHICLE, 2.0), (PROP, 0.8), (PROP, 0.5)]) == 1280


@pytest.mark.parametrize(
    ("profile", "size", "side"),
    [
        (VEHICLE, 2.0, 2048),  # 2560 px: nearest power of two
        (PROP, 0.8, 1024),
        (PROP, 0.5, 512),  # 640 px
        (PROP, 4.0, 2048),  # 5120 px, held at the prop's maximum (D2)
        (PROP, 0.05, 256),  # 64 px, raised so LOD2 still has 64 (256 >> 2)
        (VEHICLE, 0.05, 512),  # four levels: 512 >> 3 = 64
    ],
)
def test_a_parts_texture_follows_its_size(profile, size: float, side: int) -> None:
    assert kit_texture_size(profile, size, 1280) == side


def test_one_level_needs_no_more_than_the_floor() -> None:
    assert kit_texture_size(dataclasses.replace(PROP, lods=(1.0,)), 0.01, 1280) == 64


def test_an_empty_kit_has_no_density() -> None:
    with pytest.raises(ValueError):
        kit_density([])
