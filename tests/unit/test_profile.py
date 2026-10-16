"""Contract profiles: loading, every validation rule, and the no-bpy rule (addendum 4)."""

from __future__ import annotations

import ast
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import assetpipe.contract
from assetpipe.config import PROJECT_ROOT
from assetpipe.contract.profile import Profile, ProfileError, load_profile, parse_profile

VALID = {
    "name": "prop", "up_axis": "+Y", "forward_axis": "+Z", "origin": "base_center",
    "max_triangles": 20000, "max_texture_size": 2048, "max_file_bytes": 8388608,
}


def test_the_committed_prop_profile_loads() -> None:
    profile = load_profile("prop", PROJECT_ROOT / "profiles")
    assert profile == Profile(**VALID)
    assert profile.to_json() == VALID  # what the Blender job file receives


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"max_triangle": 20000}, "unknown setting 'max_triangle'"),  # the typo case
        ({"origin": ...}, "missing setting 'origin'"),
        ({"name": "hero"}, "name must be 'prop'"),
        ({"up_axis": "up"}, r"up_axis must be .* \+X, -X, \+Y"),
        ({"forward_axis": "-Y"}, "must be different"),  # +Y up, -Y forward
        ({"origin": "hinge"}, "origin must be one of"),
        ({"max_triangles": 0}, "max_triangles must be a positive whole number"),
        ({"max_triangles": True}, "max_triangles must be a positive whole number"),
        ({"max_texture_size": 20.5}, "max_texture_size must be a positive whole number"),
    ],
)
def test_invalid_profiles_are_refused(change: dict, message: str) -> None:
    data = {**VALID, **change}
    data = {k: v for k, v in data.items() if v is not ...}
    with pytest.raises(ProfileError, match=message):
        parse_profile(data, expected_name="prop")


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
