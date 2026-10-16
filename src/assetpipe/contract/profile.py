"""Contract profiles: the per-category rules normalize enforces and validate checks

Loaded from profiles/<name>.yaml. Both sides read this one definition, so the validator can never disagree
with normalise about what an asset should be.

Never imports bpy: the contract page runs outside blender. The blender script gets these values
as JSON (Profile.to_json), not by importing this module
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

AXES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
ORIGINS = ("base_center", "bounds_center")

class ProfileError(ValueError):
    """A profile file is missing, malformed or describes an impossible rule"""

@dataclass(frozen=True)
class Profile:
    name: str
    up_axis: str
    forward_axis: str
    origin: str
    max_triangles: int
    max_texture_size: int
    max_file_bytes: int

    def to_json(self) -> dict[str, Any]:
        """Plain values for theblender jon file"""
        return asdict(self)

def load_profile(name: str, profiles_dir: Path) -> Profile:
    # A profile name is never a path: "../x" never reaches the disk
    if not name.isidentifier():
        raise ProfileError(f"invalid profile name {name!r}")
    
    path = profiles_dir / f"{name}.yaml"
    if not path.is_file():
        raise ProfileError(f"no profile named {name!r}")

    # safe_load: plain data only. yaml.load can build arbitrary python objects
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return parse_profile(data, expected_name=name)

def parse_profile(data: Any, *, expected_name: str) -> Profile:
    """Validate parsed YAML. Collects every problem, then raises once"""
    if not isinstance(data, dict):
        raise ProfileError(f"profile {expected_name!r} must be a mapping of settings")

    errors: list[str] = []
    known = {f.name for f in fields(Profile)}

    # A typo (max_triangle) would otherwise be ignored and its rule never applied
    for key in sorted(set(data) - known):
        errors.append(f"unknown setting {key!r}")
    for key in sorted(known -set(data)):
        errors.append(f"missing setting {key!r}")

    if data.get("name") != expected_name:
        errors.append(f"name must be {expected_name!r}, the file's own name")

    for key in ("up_axis", "forward_axis"):
        if key in data and data[key] not in AXES:
            errors.append(f"{key} must be one of {', '.join(AXES)}")

    up, forward = data.get("up_axis"), data.get("forward_axis")
    if up in AXES and forward in AXES and up[1] == forward[1]:
        errors.append("up_axis and forward_axis must be different")

    if "origin" in data and data["origin"] not in ORIGINS:
        errors.append(f"origin must be one of {', '.join(ORIGINS)}")

    for key in ("max_triangles", "max_texture_size", "max_file_bytes"):
        value = data.get(key)
        # bool is an int in Python: `max_triangles: yes` must not mean 1
        if key in data and (isinstance(value, bool) or not isinstance(value, int) or value <=0):
            errors.append(f"{key} must be a positive whole number")

    if errors: 
        raise ProfileError(f"profile {expected_name!r}: " + "; ".join(errors))
    return Profile(**{key: data[key] for key in known})
