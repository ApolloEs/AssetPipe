"""Contract profiles: the per-category rules normalize enforces and validate checks

Loaded from profiles/<name>.yaml. Both sides read this one definition, so the validator can never disagree
with normalize about what an asset should be.

Never imports bpy: the contract package runs outside blender. The blender script gets these values
as JSON (Profile.to_json), not by importing this module

A profile may relax some hard clauses to warnings ("relaxed"), for kinds of
asset that are open by design: leaf cards, cloth, flags. Which clauses may be
relaxed at all is decided here, in code, not by the profile files: otherwise a
profile could switch the contract off.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field, fields
from itertools import pairwise
from pathlib import Path
from typing import Any

import yaml

from assetpipe import generation

AXES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
# Which side is the front, named by the preview view that shows it: four views
# a quarter turn apart about up, the first looking at the side facing +Z, the
# profile's forward. Normalize turns the chosen side to face +Z (decision 0014).
FRONTS = ("front", "right", "back", "left")
# grip: the middle of the handle, found as the narrowest band in the lower
# part of an upright item (handheld, decision 0014)
ORIGINS = ("base_center", "bounds_center", "grip")

# Geometry clauses that describe a closed solid. A sheet-like asset can be
# correct without them. Placement, size, budget, format and provenance can
# never be relaxed by any profile.
RELAXABLE = ("C1", "C4", "C5", "C6")

# Settings a profile file may leave out, and their defaults. One level: no LOD chain.
OPTIONAL = {"relaxed": (), "texture_size": 1024, "keywords": (), "generation": {}, "lods": (1.0,),
            "front_required": False, "staging": ""}

# A staging phrase is appended to a concept prompt, so it stays one short line
MAX_STAGING = 200

# A LOD chain: LOD0 and at most three cheaper levels. Each level's texture is
# half the one above, and the last must still be at least this many pixels.
MAX_LOD_LEVELS = 4
MIN_LOD_TEXTURE_SIZE = 64

class ProfileError(ValueError):
    """A profile file is missing, malformed or describes an impossible rule"""

@dataclass(frozen=True)
class Profile:
    name: str
    description: str  # one line for the interface's profile choice
    up_axis: str
    forward_axis: str
    origin: str
    max_triangles: int
    max_texture_size: int
    max_file_bytes: int
    relaxed: tuple[str, ...] = ()
    # The side of the square textures normalize bakes. Within max_texture_size,
    # which is the contract's limit (D2); this is what normalize aims for.
    texture_size: int = 1024
    # The LOD chain, as shares of LOD0's triangles: (1.0, 0.5, 0.25) makes LOD1
    # half of LOD0 and LOD2 a quarter, each baked at half the texture above
    # (decision 0011). Always starts at 1.0; (1.0,) means no chain.
    lods: tuple[float, ...] = (1.0,)
    # Words in a prompt that point to this profile, for the offline keyword
    # classifier. Not a contract rule: normalize and validate never read it.
    keywords: tuple[str, ...] = ()
    # How each provider is asked to make this kind of asset, e.g.
    # {"trellis2": {"pipeline_type": "1024_cascade"}}: the default a job's own
    # setting overrides (generation.py, decision 0010). Not a contract rule:
    # normalize and validate never read it.
    generation: dict[str, dict[str, str]] = field(default_factory=dict, hash=False)
    # Whether someone must say which side is the front at the asset gate (A3).
    # For assets with a front: vehicles, characters, handheld items.
    front_required: bool = False
    # A phrase appended to the concept prompt when the job's profile is known
    # before concepts are drawn ("standing upright, handle at the bottom").
    # Not a contract rule: normalize and validate never read it.
    staging: str = ""
    # A hash of the file's contents, stored with every validation result: if
    # the file is edited later, old results still say which rules they used.
    # Not a setting; never written in the file.
    fingerprint: str = field(default="", compare=False)

    def to_json(self) -> dict[str, Any]:
        """Plain values for the blender job file"""
        values = asdict(self)
        values["relaxed"] = list(self.relaxed)
        values["lods"] = list(self.lods)
        # Only what normalize needs: A3 is checked by the contract alone
        del values["fingerprint"], values["keywords"], values["generation"]
        del values["front_required"], values["staging"]
        return values

def load_profile(name: str, profiles_dir: Path) -> Profile:
    # A profile name is never a path: "../x" never reaches the disk
    if not name.isidentifier():
        raise ProfileError(f"invalid profile name {name!r}")

    path = profiles_dir / f"{name}.yaml"
    if not path.is_file():
        raise ProfileError(f"no profile named {name!r}")

    raw = path.read_bytes()
    # safe_load: plain data only. yaml.load can build arbitrary python objects
    data = yaml.safe_load(raw.decode("utf-8"))
    profile = parse_profile(data, expected_name=name)
    fingerprint = "sha256:" + hashlib.sha256(raw).hexdigest()[:16]
    return Profile(**{
        **asdict(profile),
        "relaxed": profile.relaxed,
        "keywords": profile.keywords,
        "lods": profile.lods,
        "fingerprint": fingerprint,
    })

def list_profiles(profiles_dir: Path) -> list[Profile]:
    """Every valid profile, by name, for the interface. A broken file raises:
    it should be fixed, not silently left out of the list."""
    return [load_profile(path.stem, profiles_dir) for path in sorted(profiles_dir.glob("*.yaml"))]

def parse_profile(data: Any, *, expected_name: str) -> Profile:
    """Validate parsed YAML. Collects every problem, then raises once"""
    if not isinstance(data, dict):
        raise ProfileError(f"profile {expected_name!r} must be a mapping of settings")

    errors: list[str] = []
    known = {f.name for f in fields(Profile)} - {"fingerprint"}
    required = known - set(OPTIONAL)

    # A typo (max_triangle) would otherwise be ignored and its rule never applied
    for key in sorted(set(data) - known):
        errors.append(f"unknown setting {key!r}")
    for key in sorted(required -set(data)):
        errors.append(f"missing setting {key!r}")

    if data.get("name") != expected_name:
        errors.append(f"name must be {expected_name!r}, the file's own name")

    description = data.get("description")
    if "description" in data and (not isinstance(description, str) or not description.strip()):
        errors.append("description must be a short line of text")

    for key in ("up_axis", "forward_axis"):
        if key in data and data[key] not in AXES:
            errors.append(f"{key} must be one of {', '.join(AXES)}")

    up, forward = data.get("up_axis"), data.get("forward_axis")
    if up in AXES and forward in AXES and up[1] == forward[1]:
        errors.append("up_axis and forward_axis must be different")

    if "origin" in data and data["origin"] not in ORIGINS:
        errors.append(f"origin must be one of {', '.join(ORIGINS)}")

    for key in ("max_triangles", "max_texture_size", "max_file_bytes", "texture_size"):
        value = data.get(key)
        # bool is an int in Python: `max_triangles: yes` must not mean 1
        if key in data and (isinstance(value, bool) or not isinstance(value, int) or value <=0):
            errors.append(f"{key} must be a positive whole number")

    size, limit = data.get("texture_size", OPTIONAL["texture_size"]), data.get("max_texture_size")
    if isinstance(size, int) and not isinstance(size, bool) and size > 0:
        # Mipmaps halve cleanly only from a power of two.
        if size & (size - 1):
            errors.append("texture_size must be a power of two")
        if isinstance(limit, int) and not isinstance(limit, bool) and size > limit:
            errors.append("texture_size must not exceed max_texture_size")

    lods = data.get("lods", list(OPTIONAL["lods"]))
    errors.extend(_lod_errors(lods, size))

    relaxed = data.get("relaxed", [])
    if not isinstance(relaxed, list) or not all(isinstance(c, str) for c in relaxed):
        errors.append("relaxed must be a list of clause names")
    else:
        for clause in relaxed:
            if clause not in RELAXABLE:
                errors.append(f"clause {clause!r} cannot be relaxed; only {', '.join(RELAXABLE)} can")
        if len(set(relaxed)) != len(relaxed):
            errors.append("relaxed lists a clause twice")

    keywords = data.get("keywords", [])
    # Lower-case single words: the classifier compares them with the prompt's words
    if not isinstance(keywords, list) or not all(
        isinstance(k, str) and k.isalpha() and k.islower() for k in keywords
    ):
        errors.append("keywords must be a list of lower-case words")
    elif len(set(keywords)) != len(keywords):
        errors.append("keywords lists a word twice")

    if "front_required" in data and not isinstance(data["front_required"], bool):
        errors.append("front_required must be true or false")

    staging = data.get("staging", "")
    if not isinstance(staging, str) or "\n" in staging or len(staging) > MAX_STAGING:
        errors.append(f"staging must be one line of text, at most {MAX_STAGING} characters")

    blocks = data.get("generation", {})
    if not isinstance(blocks, dict):
        errors.append("generation must be a mapping of provider names to settings")
    else:
        for provider, block in blocks.items():
            errors.extend(f"generation: {e}" for e in generation.check(str(provider), block))

    if errors:
        raise ProfileError(f"profile {expected_name!r}: " + "; ".join(errors))
    values = {key: data[key] for key in known if key in data}
    values["relaxed"] = tuple(relaxed)
    values["keywords"] = tuple(keywords)
    values.setdefault("texture_size", OPTIONAL["texture_size"])
    values["staging"] = str(values.get("staging", "")).strip().rstrip(".")
    values["lods"] = tuple(float(share) for share in lods)
    values["generation"] = {provider: dict(block) for provider, block in blocks.items()}
    return Profile(**values)

def _lod_errors(lods: Any, texture_size: Any) -> list[str]:
    """What is wrong with a profile's LOD chain, if anything"""
    # bool is an int in Python: `lods: [yes]` must not mean 1.0
    if not isinstance(lods, list) or not lods or not all(
        isinstance(s, (int, float)) and not isinstance(s, bool) for s in lods
    ):
        return ["lods must be a list of numbers, starting with 1.0"]
    errors = []
    if lods[0] != 1.0:
        errors.append("lods must start with 1.0: LOD0 is the asset itself")
    if any(later >= earlier for earlier, later in pairwise(lods)) or lods[-1] <= 0:
        errors.append("lods must decrease from one level to the next and stay above 0")
    whole = isinstance(texture_size, int) and not isinstance(texture_size, bool) and texture_size > 0
    if len(lods) > MAX_LOD_LEVELS:
        errors.append(f"lods allows at most {MAX_LOD_LEVELS} levels")
    elif whole and texture_size >> (len(lods) - 1) < MIN_LOD_TEXTURE_SIZE:
        errors.append(
            f"lods halves texture_size at each level: the last must still be "
            f"at least {MIN_LOD_TEXTURE_SIZE} px"
        )
    return errors
