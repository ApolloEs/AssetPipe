"""normalize.py picks the LOD chain's targets by the contract's own rule: it
runs inside Blender and cannot import the contract, so a test runs both and
keeps them from drifting apart (as test_normalize_weld does for the weld)."""

from __future__ import annotations

import ast
import dataclasses

import pytest

from assetpipe.config import PROJECT_ROOT
from assetpipe.contract.clauses.lods import MIN_LEVEL_TRIANGLES, lod_targets
from assetpipe.contract.profile import Profile

PROFILE = Profile(
    name="prop", description="test prop", up_axis="+Y", forward_axis="+Z", origin="base_center",
    max_triangles=20000, max_texture_size=2048, max_file_bytes=8388608, texture_size=1024,
)


def blender_level_targets():
    """normalize.py's level_targets, lifted out of the script without running it
    (the script imports bpy at the top)."""
    source = (PROJECT_ROOT / "blender" / "normalize.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "level_targets")
    namespace: dict = {}
    # Our own file's function, compiled alone: nothing outside the repo runs here
    exec(compile(ast.Module([function], type_ignores=[]), "normalize.py", "exec"), namespace)  # noqa: S102
    return namespace["level_targets"]


@pytest.mark.parametrize("lods", [(1.0,), (1.0, 0.5), (1.0, 0.5, 0.25), (1.0, 0.6, 0.3, 0.1)])
@pytest.mark.parametrize("lod0_triangles", [12, 300, 399, 400, 401, 799, 801, 1999, 19072, 20000])
def test_normalize_aims_at_the_targets_d4_judges(lods: tuple, lod0_triangles: int) -> None:
    profile = dataclasses.replace(PROFILE, lods=lods)
    expected = [
        {"level": t.level, "share": t.share, "target": t.triangles, "texture_size": t.texture_size}
        for t in lod_targets(lod0_triangles, profile)
    ]
    made = blender_level_targets()(lod0_triangles, list(lods), profile.texture_size, MIN_LEVEL_TRIANGLES)
    assert made == expected
