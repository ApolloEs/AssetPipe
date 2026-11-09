"""Contract profiles: loading, every validation rule, and the no-bpy rule (addendum 4)."""

from __future__ import annotations

import ast
from dataclasses import replace
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import assetpipe.contract
from assetpipe.config import PROJECT_ROOT
from assetpipe.contract.profile import (
    RELAXABLE,
    Profile,
    ProfileError,
    list_profiles,
    load_profile,
    parse_profile,
)
from assetpipe.generation import TRELLIS_PIPELINE_TYPES

VALID = {
    "name": "prop",
    "description": "Floor-standing solid object (crate, barrel, cannon, chair), up to 20k triangles",
    "up_axis": "+Y", "forward_axis": "+Z", "origin": "base_center",
    "max_triangles": 20000, "max_texture_size": 2048, "max_file_bytes": 8388608,
    "texture_size": 1024,
}


def test_the_committed_prop_profile_loads() -> None:
    profile = load_profile("prop", PROJECT_ROOT / "profiles")
    assert "crate" in profile.keywords
    # the fingerprint is not part of equality
    assert replace(profile, keywords=(), generation={}, lods=(1.0,)) == Profile(**VALID)
    assert profile.relaxed == ()  # a solid prop relaxes nothing
    assert profile.lods == (1.0, 0.5, 0.25)
    assert profile.generation["trellis2"]["pipeline_type"] in TRELLIS_PIPELINE_TYPES
    # What the Blender job file receives: every contract setting and the LOD
    # chain, but no fingerprint, no classifier keywords and no generation settings.
    assert profile.to_json() == {**VALID, "relaxed": [], "lods": [1.0, 0.5, 0.25]}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"max_triangle": 20000}, "unknown setting 'max_triangle'"),  # the typo case
        ({"origin": ...}, "missing setting 'origin'"),
        ({"name": "hero"}, "name must be 'prop'"),
        ({"up_axis": "up"}, r"up_axis must be .* \+X, -X, \+Y"),
        ({"forward_axis": "-Y"}, "must be different"),  # +Y up, -Y forward
        ({"origin": "hinge"}, "origin must be one of"),
        ({"front_required": "yes"}, "front_required must be true or false"),
        ({"front_required": 1}, "front_required must be true or false"),
        ({"staging": 3}, "staging must be one line of text"),
        ({"staging": "upright\nhandle down"},"staging must be one line of text"),
        ({"staging": "x" * 201}, "staging must be one line of text"),
        ({"max_triangles": 0}, "max_triangles must be a positive whole number"),
        ({"max_triangles": True}, "max_triangles must be a positive whole number"),
        ({"max_texture_size": 20.5}, "max_texture_size must be a positive whole number"),
        ({"description": "  "}, "description must be"),
        ({"relaxed": ["B1"]}, "clause 'B1' cannot be relaxed"),  # size is never negotiable
        ({"relaxed": ["format"]}, "clause 'format' cannot be relaxed"),
        ({"relaxed": ["C1", "C1"]}, "relaxed lists a clause twice"),
        ({"relaxed": "C1"}, "relaxed must be a list"),
        ({"fingerprint": "sha256:x"}, "unknown setting 'fingerprint'"),  # computed, never written
        ({"texture_size": 1000}, "texture_size must be a power of two"),
        ({"texture_size": 4096}, "texture_size must not exceed max_texture_size"),
        ({"texture_size": 0}, "texture_size must be a positive whole number"),
        ({"keywords": "tree"}, "keywords must be a list of lower-case words"),
        ({"keywords": ["Tree"]}, "keywords must be a list of lower-case words"),
        ({"keywords": ["pine tree"]}, "keywords must be a list of lower-case words"),
        ({"keywords": [1]}, "keywords must be a list of lower-case words"),
        ({"keywords": ["tree", "tree"]}, "keywords lists a word twice"),
        ({"generation": "512"}, "generation must be a mapping"),
        ({"generation": {"trellis3": {}}}, "provider 'trellis3' takes no generation settings"),
        ({"generation": {"trellis2": "512"}}, "generation must be an object of settings"),
        ({"generation": {"trellis2": {"resolution": "512"}}}, "unknown generation setting 'resolution'"),
        # unquoted in YAML, 512 is a number: the message shows the quotes
        ({"generation": {"trellis2": {"pipeline_type": 512}}}, "pipeline_type must be one of '512'"),
        ({"generation": {"trellis2": {"pipeline_type": "1536_cascade"}}}, "pipeline_type must be one of"),
        ({"lods": 0.5}, "lods must be a list of numbers"),
        ({"lods": []}, "lods must be a list of numbers"),
        ({"lods": [1.0, "half"]}, "lods must be a list of numbers"),
        ({"lods": [True, 0.5]}, "lods must be a list of numbers"),
        ({"lods": [0.5, 0.25]}, "lods must start with 1.0"),
        ({"lods": [1.0, 0.5, 0.5]}, "lods must decrease"),
        ({"lods": [1.0, 0.6, 0.8]}, "lods must decrease"),
        ({"lods": [1.0, 0.5, 0.0]}, "stay above 0"),
        ({"lods": [1.0, 0.5, 0.25, 0.125, 0.0625]}, "at most 4 levels"),
        # 128 px halved three times is 16 px
        ({"texture_size": 128, "lods": [1.0, 0.5, 0.25, 0.125]}, "at least 64 px"),
    ],
)
def test_invalid_profiles_are_refused(change: dict, message: str) -> None:
    data = {**VALID, **change}
    data = {k: v for k, v in data.items() if v is not ...}
    with pytest.raises(ProfileError, match=message):
        parse_profile(data, expected_name="prop")


def test_texture_size_defaults_when_left_out() -> None:
    data = {k: v for k, v in VALID.items() if k != "texture_size"}
    assert parse_profile(data, expected_name="prop").texture_size == 1024


def test_lods_default_to_one_level_and_are_kept_as_floats() -> None:
    assert parse_profile(VALID, expected_name="prop").lods == (1.0,)
    profile = parse_profile({**VALID, "lods": [1, 0.5, 0.25, 0.125]}, expected_name="prop")
    assert profile.lods == (1.0, 0.5, 0.25, 0.125)
    assert all(isinstance(share, float) for share in profile.lods)


def test_generation_settings_are_optional_and_kept_per_provider() -> None:
    assert parse_profile(VALID, expected_name="prop").generation == {}
    data = {**VALID, "generation": {"trellis2": {"pipeline_type": "1024_cascade"}}}
    assert parse_profile(data, expected_name="prop").generation == {"trellis2": {"pipeline_type": "1024_cascade"}}


def test_the_committed_foliage_profile_relaxes_only_solid_clauses() -> None:
    foliage = load_profile("foliage", PROJECT_ROOT / "profiles")
    assert foliage.relaxed == ("C1", "C4")
    assert set(foliage.relaxed) <= set(RELAXABLE)
    assert foliage.lods[0] == 1.0 and len(foliage.lods) >= 2


def test_every_committed_profile_is_listed_and_valid() -> None:
    profiles = list_profiles(PROJECT_ROOT / "profiles")
    assert [p.name for p in profiles] == ["architecture", "character", "foliage", "handheld", "prop", "small_item", "vehicle"]
    assert all(p.description and p.fingerprint.startswith("sha256:") for p in profiles)


def test_the_fingerprint_follows_the_files_contents(tmp_path: Path) -> None:
    source = (PROJECT_ROOT / "profiles" / "prop.yaml").read_text(encoding="utf-8")
    (tmp_path / "prop.yaml").write_text(source, encoding="utf-8")
    first = load_profile("prop", tmp_path).fingerprint
    assert load_profile("prop", tmp_path).fingerprint == first  # stable

    (tmp_path / "prop.yaml").write_text(source.replace("20000", "15000"), encoding="utf-8")
    assert load_profile("prop", tmp_path).fingerprint != first  # an edit is visible


def test_every_problem_is_reported_at_once() -> None:
    with pytest.raises(ProfileError) as caught:
        parse_profile({"name": "prop", "up_axis": "sideways"}, expected_name="prop")
    message = str(caught.value)
    assert "up_axis must be" in message
    assert "missing setting 'max_triangles'" in message


def test_a_profile_file_that_is_not_a_mapping_is_refused(tmp_path: Path) -> None:
    (tmp_path / "prop.yaml").write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ProfileError, match="must be a mapping"):
        load_profile("prop", tmp_path)


@pytest.mark.parametrize("name", ["hero", "../profiles/prop", "prop.yaml", ""])
def test_unknown_or_path_like_names_are_refused(name: str) -> None:
    with pytest.raises(ProfileError):
        load_profile(name, PROJECT_ROOT / "profiles")


def test_yaml_tags_cannot_build_objects(tmp_path: Path) -> None:
    """safe_load: a tag that would run Python code is refused, never executed."""
    (tmp_path / "prop.yaml").write_text("name: !!python/object/apply:os.getcwd []\n", encoding="utf-8")
    with pytest.raises(yaml.constructor.ConstructorError):
        load_profile("prop", tmp_path)


# --- addendum 4: the contract never imports bpy ----------------------------------------


def contract_modules() -> list[str]:
    return [
        module.name
        for module in pkgutil.walk_packages(assetpipe.contract.__path__, "assetpipe.contract.")
    ]


def test_no_contract_source_mentions_bpy() -> None:
    """Static: catches an import even in a code path no test happens to run."""
    root = Path(assetpipe.contract.__file__).parent
    offenders = []
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = (
                [a.name for a in node.names] if isinstance(node, ast.Import)
                else [node.module or ""] if isinstance(node, ast.ImportFrom)
                else []
            )
            if any(n == "bpy" or n.startswith(("bpy.", "bmesh", "mathutils")) for n in names):
                offenders.append(f"{path.relative_to(root)}:{node.lineno}")
    assert offenders == []


def test_importing_the_contract_never_loads_bpy() -> None:
    """Dynamic: in a fresh interpreter, import every contract module and look."""
    modules = ["assetpipe.contract", *contract_modules()]
    code = (
        "import importlib, sys\n"
        f"for name in {modules!r}: importlib.import_module(name)\n"
        "blender = sorted(m for m in sys.modules if m.split('.')[0] in ('bpy', 'bmesh', 'mathutils'))\n"
        "assert not blender, blender\n"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_front_and_staging_are_optional_and_never_reach_blender() -> None:
    plain = parse_profile(VALID, expected_name="prop")
    assert (plain.front_required, plain.staging) == (False, "")
    data = {**VALID, "front_required": True, "staging": "  standing upright, handle down. ", "origin": "grip"}
    profile = parse_profile(data, expected_name="prop")
    assert profile.front_required is True
    assert profile.staging == "standing upright, handle down"  # trimmed, no closing full stop
    assert profile.origin == "grip"
    values = profile.to_json()
    assert "front_required" not in values and "staging" not in values
    assert values["origin"] == "grip"


@pytest.mark.parametrize(
    ("name", "origin", "front_required", "staged"),
    [
        ("vehicle", "base_center", True, False),  # its phrase drew wheels on a boat
        ("character", "base_center", True, True),
        ("handheld", "grip", True, True),
        ("small_item", "base_center", False, False),
        ("prop", "base_center", False, False),
        ("foliage", "base_center", False, False),
    ],
)
def test_the_committed_profiles_placement_front_and_staging(
    name: str, origin: str, front_required: bool, staged: bool
) -> None:
    profile = load_profile(name, PROJECT_ROOT / "profiles")
    assert (profile.origin, profile.front_required, bool(profile.staging)) == (origin, front_required, staged)
    assert profile.relaxed == () or name == "foliage"
    assert profile.texture_size <= profile.max_texture_size


def test_no_keyword_points_to_two_profiles() -> None:
    seen: dict[str, str] = {}
    for profile in list_profiles(PROJECT_ROOT / "profiles"):
        for word in profile.keywords:
            assert word not in seen, f"{word!r} is in both {seen[word]} and {profile.name}"
            seen[word] = profile.name
