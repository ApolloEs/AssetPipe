"""A kit put together: how its parts are laid out, its own clauses, and kit.json.

No database, no Blender: stages/kit_assemble.py gathers the facts, Blender
measures the parts (blender/assemble.py), and these rules turn both into what
the kit gate shows and what ships.

kit.json is the kit's manifest for an engine or a person: every part with its
files, pivot, box and placements, the grid, the licences, and the kit's
clauses. File paths are as storage holds them, the same paths the web app
serves under /files/.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from assetpipe.contract import CONTRACT_VERSION
from assetpipe.contract.clauses.kit import (
    k4_texel_density,
    k5_all_shipped,
    texel_density,
)
from assetpipe.contract.report import ClauseResult

KIT_FORMAT = "assetpipe-kit/1"


@dataclass(frozen=True)
class ShippedPart:
    """A kit part with an asset: what the plan asked of it, and what shipped."""

    part_id: str
    key: str
    name: str
    profile: str
    size_m: float
    count: int
    pivot: Mapping[str, str]
    box_m: Any  # [width, height, depth] or None
    placements: Sequence[Mapping[str, float]]
    glb: str
    fbx: str | None
    thumbnail: str | None
    lods: Any
    triangles: int
    output_licence: str


def layout_for(parts: Sequence[ShippedPart]) -> str:
    """placed when the plan places every shipped part, else line.

    All or nothing: a part placed by the plan beside one lined up would
    overlap it, since the line knows nothing of the plan's coordinates.
    """
    return "placed" if parts and all(part.placements for part in parts) else "line"


def kit_checks(planned: Sequence[str], measured: Mapping[str, Mapping[str, Any]]) -> list[ClauseResult]:
    """K4 and K5, from Blender's measurements of each shipped part (by key)."""
    densities = {key: texel_density(m["texture_px"], max(m["size_m"])) for key, m in measured.items()}
    return [k4_texel_density(densities), k5_all_shipped(planned, measured.keys())]


def checks_json(results: Sequence[ClauseResult]) -> list[dict[str, Any]]:
    return [{"clause": r.clause, "title": r.title, "severity": r.severity, "passed": r.passed, "detail": r.detail}
            for r in results]


def kit_json(*, job_id: str, prompt: str, plan: Mapping[str, Any], parts: Sequence[ShippedPart], layout: str,
             measured: Mapping[str, Mapping[str, Any]], files: Mapping[str, str],
             checks: Sequence[ClauseResult], source_licence: str | None) -> dict[str, Any]:
    shipped = {part.key for part in parts}
    licences = sorted({part.output_licence for part in parts} | ({source_licence} if source_licence else set()))
    return {
        "format": KIT_FORMAT,
        "job_id": job_id,
        "prompt": prompt,
        "style": plan.get("style"),
        "grid_m": plan.get("grid_m"),
        "layout": layout,
        "files": dict(files),
        "parts": [
            {
                "key": part.key, "name": part.name, "profile": part.profile, "count": part.count,
                "size_m": part.size_m, "box_m": part.box_m, "pivot": dict(part.pivot),
                "placements": [dict(p) for p in part.placements],
                "measured_size_m": measured[part.key]["size_m"], "texture_px": measured[part.key]["texture_px"],
                "triangles": part.triangles, "output_licence": part.output_licence,
                "files": {"glb": part.glb, "fbx": part.fbx, "turntable": part.thumbnail,
                          "lods": [level["glb_path"] for level in part.lods or []]},
            }
            for part in parts
        ],
        "missing": [p["key"] for p in plan.get("parts", []) if p["key"] not in shipped],
        "licences": licences,
        "contract_version": CONTRACT_VERSION,
        "checks": checks_json(checks),
    }
