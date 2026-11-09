"""A kit plan: the parts one prompt splits into, as the planner drafts them and you edit them.

Stored in kit_manifests.manifest. No database and no Flask: the planner, the
plan gate and the tests all use these rules, so a draft and a hand edit are
checked alike.

The shape, as JSON:

    {"style": "white painted panels with orange trim",
     "grid_m": null,
     "parts": [{"name": "Thruster", "prompt": "a single rocket thruster", "size_m": 0.8,
                "box_m": null, "profile": "prop", "count": 4,
                "pivot": {"x": "mid", "y": "min", "z": "mid"},
                "placements": [{"x": 1.0, "y": 0.0, "z": 0.0, "turn": 0.0}]}]}

- style: one phrase every part is drawn with (decision 0016).
- grid_m: set for a modular kit. Every part then has a box, whose sides are
  multiples of it; a side of at most half the grid is a thickness, and exempt.
- box_m: {"width", "height", "depth"} in metres, along glTF's X, Y and Z.
- size_m: the longest side. With a box, it is the box's longest side.
- pivot: where the origin goes, as a point on the part's box, per axis min, mid
  or max. A floor object is mid, min, mid; a door's hinge min, mid, mid.
- count: how many times the one generated part is used.
- placements: where each use goes in the assembled preview, in metres, with a
  turn about up in degrees. Empty: the kit gate lines the parts up.
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

MAX_PARTS = 12
MAX_COUNT = 32
MAX_NAME = 60
MAX_STYLE = 200
MAX_PART_PROMPT = 500
PIVOT_VALUES = ("min", "mid", "max")
BOX_SIDES = ("width", "height", "depth")
AXES = ("x", "y", "z")
FLOOR_PIVOT = {"x": "mid", "y": "min", "z": "mid"}

# What the generator draws for a wall: asked for anything, height / width stays
# about here (decision 0016). Outside it, the mesh needs more stretch than K2 allows.
DRAWN_RATIO_LOW = 0.65
DRAWN_RATIO_HIGH = 1.15
# How close to a whole number of grid cells a side must be
GRID_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Placement:
    x: float
    y: float
    z: float
    turn: float = 0.0


@dataclass(frozen=True)
class PlanPart:
    key: str  # unique in the plan, from the name: names the part in kit.json
    name: str
    prompt: str
    size_m: float
    profile: str
    count: int
    pivot: tuple[str, str, str]
    box_m: tuple[float, float, float] | None = None
    placements: tuple[Placement, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "key": self.key, "name": self.name, "prompt": self.prompt, "size_m": self.size_m,
            "box_m": dict(zip(BOX_SIDES, self.box_m, strict=True)) if self.box_m else None,
            "profile": self.profile, "count": self.count,
            "pivot": dict(zip(AXES, self.pivot, strict=True)),
            "placements": [{"x": p.x, "y": p.y, "z": p.z, "turn": p.turn} for p in self.placements],
        }


@dataclass(frozen=True)
class KitPlan:
    style: str
    grid_m: float | None
    parts: tuple[PlanPart, ...]

    def to_json(self) -> dict[str, Any]:
        return {"style": self.style, "grid_m": self.grid_m, "parts": [p.to_json() for p in self.parts]}


def _number(value: Any) -> float | None:
    """A finite number, or None. bool is an int in Python: `true` must not mean 1."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def part_key(name: str, taken: Collection[str]) -> str:
    """A lower-case slug of the name, numbered when another part already has it."""
    base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "part"
    key, n = base, 2
    while key in taken:
        key, n = f"{base}_{n}", n + 1
    return key


def _on_grid(side: float, grid: float) -> bool:
    """A whole number of cells, or a thickness: at most half a cell."""
    if side <= grid / 2:
        return True
    cells = side / grid
    return abs(cells - round(cells)) <= GRID_TOLERANCE


def _parse_box(raw: Any, grid: float | None, errors: list[str], label: str) -> tuple[float, float, float] | None:
    if raw is None:
        if grid is not None:
            errors.append(f"{label}: a grid kit needs a box: width, height and depth")
        return None
    if grid is None:
        errors.append(f"{label}: a box needs a grid size for the kit")
        return None
    sides = [_number(raw.get(side)) if isinstance(raw, Mapping) else None for side in BOX_SIDES]
    if any(side is None or side <= 0 for side in sides):
        errors.append(f"{label}: the box's width, height and depth must be positive numbers")
        return None
    width, height, depth = sides
    for side, value in zip(BOX_SIDES, sides, strict=True):
        if not _on_grid(value, grid):
            errors.append(f"{label}: the box's {side} {value:g} m is not a multiple of the {grid:g} m grid")
    return width, height, depth


def _parse_pivot(raw: Any, errors: list[str], label: str) -> tuple[str, str, str]:
    values = tuple(raw.get(axis) if isinstance(raw, Mapping) else None for axis in AXES)
    if any(value not in PIVOT_VALUES for value in values):
        errors.append(f"{label}: the pivot needs min, mid or max on each of x, y and z")
        return tuple(FLOOR_PIVOT[axis] for axis in AXES)
    return values


def _parse_placements(raw: Any, count: int, errors: list[str], label: str) -> tuple[Placement, ...]:
    if raw in (None, []):
        return ()
    if not isinstance(raw, list):
        errors.append(f"{label}: placements must be x y z, with an optional turn, separated by ;")
        return ()
    placements = []
    for item in raw:
        values = [_number(item.get(axis)) if isinstance(item, Mapping) else None for axis in (*AXES, "turn")]
        if any(value is None for value in values):
            errors.append(f"{label}: placements must be x y z, with an optional turn, separated by ;")
            return ()
        placements.append(Placement(*values))
    if len(placements) != count:
        errors.append(f"{label}: {len(placements)} placement(s) for a count of {count}")
    return tuple(placements)


def _parse_part(raw: Any, grid: float | None, profiles: Collection[str], taken: set[str], errors: list[str],
                number: int) -> PlanPart | None:
    if not isinstance(raw, Mapping):
        errors.append(f"part {number}: must be an object")
        return None
    name = raw.get("name")
    name = name.strip() if isinstance(name, str) else ""
    label = f"part {number} ({name})" if name else f"part {number}"
    if not name or len(name) > MAX_NAME:
        errors.append(f"{label}: needs a name of at most {MAX_NAME} characters")

    prompt = raw.get("prompt")
    prompt = prompt.strip() if isinstance(prompt, str) else ""
    if not prompt or len(prompt) > MAX_PART_PROMPT:
        errors.append(f"{label}: needs a prompt of at most {MAX_PART_PROMPT} characters")

    profile = raw.get("profile")
    if profile not in profiles:
        errors.append(f"{label}: choose a profile")

    count = raw.get("count")
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_COUNT:
        errors.append(f"{label}: count must be a whole number from 1 to {MAX_COUNT}")
        count = 1

    box = _parse_box(raw.get("box_m"), grid, errors, label)
    size = max(box) if box else _number(raw.get("size_m"))
    if size is None or size <= 0:
        errors.append(f"{label}: size must be a positive number of metres")
        size = 1.0

    pivot = _parse_pivot(raw.get("pivot"), errors, label)
    placements = _parse_placements(raw.get("placements"), count, errors, label)
    key = part_key(name, taken)
    taken.add(key)
    return PlanPart(key=key, name=name, prompt=prompt, size_m=size, profile=str(profile), count=count,
                    pivot=pivot, box_m=box, placements=placements)


def parse_plan(data: Any, profiles: Collection[str]) -> tuple[KitPlan | None, list[str]]:
    """Check a plan. Returns (the plan, every problem); the plan is None on any problem."""
    if not isinstance(data, Mapping):
        return None, ["a plan must be an object"]
    errors: list[str] = []

    style = data.get("style")
    style = " ".join(style.split()) if isinstance(style, str) else ""
    if not style or len(style) > MAX_STYLE:
        errors.append(f"the style must be one phrase of at most {MAX_STYLE} characters")

    grid: float | None = None
    if data.get("grid_m") is not None:
        grid = _number(data["grid_m"])
        if grid is None or grid <= 0:
            errors.append("the grid size must be a positive number of metres, or empty")
            grid = None

    raw_parts = data.get("parts")
    if not isinstance(raw_parts, list) or not raw_parts:
        return None, [*errors, "a plan needs at least one part"]
    if len(raw_parts) > MAX_PARTS:
        errors.append(f"a kit has at most {MAX_PARTS} parts, this one has {len(raw_parts)}")

    taken: set[str] = set()
    parts = [_parse_part(raw, grid, profiles, taken, errors, i)
             for i, raw in enumerate(raw_parts, start=1)]
    if errors:
        return None, errors
    return KitPlan(style=style, grid_m=grid, parts=tuple(parts)), []


def plan_warnings(plan: KitPlan) -> list[str]:
    """What is allowed, but likely to disappoint. Shown at the gate; decides nothing."""
    warnings = []
    for part in plan.parts:
        if not part.box_m:
            continue
        width, height, depth = part.box_m
        if height == min(part.box_m):  # a floor tile: flat, so the wall's rule says nothing
            continue
        ratio = height / max(width, depth)
        if not DRAWN_RATIO_LOW <= ratio <= DRAWN_RATIO_HIGH:
            warnings.append(
                f"{part.name}: a height of {ratio:.2f} x its width is outside what gets drawn "
                f"({DRAWN_RATIO_LOW:g} to {DRAWN_RATIO_HIGH:g}); the mesh may need too much stretch to fit its box"
            )
    return warnings


def fallback_plan(prompt: str, size_m: float, profile: str | None) -> dict[str, Any]:
    """The table the gate opens with when no draft could be made: one row to start from.

    Not a valid plan until someone writes the style: nothing is guessed.
    """
    return {
        "style": "",
        "grid_m": None,
        "parts": [{"name": "Whole", "prompt": prompt, "size_m": size_m, "box_m": None, "profile": profile,
                   "count": 1, "pivot": dict(FLOOR_PIVOT), "placements": []}],
    }


# --- the form ---------------------------------------------------------------------


def _typed_number(text: str | None) -> float | str | None:
    """Empty is None. A number is a float. Anything else stays text, for parse_plan to name."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return text


def _typed_count(text: str | None) -> int | str | None:
    text = (text or "").strip()
    if not text:
        return 1
    try:
        return int(text)
    except ValueError:
        return text


def placements_from_text(text: str | None) -> list[dict[str, float]] | str:
    """`0 0 0; 3 0 0 90`: x y z and an optional turn. What does not parse stays text."""
    text = (text or "").strip()
    if not text:
        return []
    placements = []
    for chunk in text.split(";"):
        try:
            values = [float(value) for value in chunk.split()]
        except ValueError:
            return text
        if len(values) not in (3, 4):
            return text
        x, y, z, *turn = values
        placements.append({"x": x, "y": y, "z": z, "turn": turn[0] if turn else 0.0})
    return placements


def placements_to_text(placements: Any) -> str:
    """The form's text for what is stored, or what was typed and did not parse."""
    if isinstance(placements, str):
        return placements
    return "; ".join(
        " ".join(f"{p[axis]:g}" for axis in AXES) + (f" {p['turn']:g}" if p.get("turn") else "")
        for p in placements or []
    )


def plan_from_form(form: Mapping[str, str]) -> dict[str, Any]:
    """The plan form's fields as a plan, typed values kept: parse_plan names what is wrong,
    and the form can show it again as typed. A part ticked Remove, or with no name and
    no prompt, is not a part."""
    numbers = sorted({int(m.group(1)) for key in form if (m := re.fullmatch(r"part-(\d+)-name", key))})
    parts = []
    for i in numbers:
        field = lambda name: form.get(f"part-{i}-{name}", "")  # noqa: B023 - used at once
        if field("remove") or (not field("name").strip() and not field("prompt").strip()):
            continue
        sides = {side: _typed_number(field(side)) for side in BOX_SIDES}
        parts.append({
            "name": field("name"),
            "prompt": field("prompt"),
            "size_m": _typed_number(field("size")),
            "box_m": sides if any(value is not None for value in sides.values()) else None,
            "profile": field("profile") or None,
            "count": _typed_count(field("count")),
            "pivot": {axis: field(f"pivot-{axis}") for axis in AXES},
            "placements": placements_from_text(field("placements")),
        })
    return {"style": form.get("style", ""), "grid_m": _typed_number(form.get("grid_m")), "parts": parts}
