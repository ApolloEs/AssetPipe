"""Clauses for the optimized file (after gltfpack).

The full mesh contract judged the normalized file. gltfpack's quantization
deliberately puts a de-quantizing scale and offset on the node, so A4 would
fail here by design; addendum 7 therefore asks only for the format check
afterwards. P1 adds the one thing that must not have changed: the triangle
count, read from the file's own structure, without decoding the quantized data.
"""

from __future__ import annotations

from typing import Any

from assetpipe.contract.report import HARD, ClauseResult

TRIANGLES = 4  # glTF primitive mode; also the default when "mode" is absent


def triangle_count(gltf: dict[str, Any]) -> int:
    """Triangles drawn by the scene's nodes, from accessor counts alone.

    Raises ValueError for a primitive that is not a triangle list: a file
    gltfpack should never produce, and one whose count would mean nothing.
    """
    accessors = gltf.get("accessors", [])
    total = 0
    for node in gltf.get("nodes", []):
        if "mesh" not in node:
            continue
        for primitive in gltf["meshes"][node["mesh"]]["primitives"]:
            if primitive.get("mode", TRIANGLES) != TRIANGLES:
                raise ValueError(f"primitive mode {primitive.get('mode')} is not a triangle list")
            if "indices" in primitive:
                corners = accessors[primitive["indices"]]["count"]
            else:
                corners = accessors[primitive["attributes"]["POSITION"]]["count"]
            total += corners // 3
    return total


def p1_triangles_preserved(gltf: dict[str, Any], normalized_triangles: int) -> ClauseResult:
    try:
        triangles = triangle_count(gltf)
        reason = None
    except ValueError as exc:
        triangles, reason = None, str(exc)
    detail = {"optimized": triangles, "normalized": normalized_triangles}
    if reason:
        detail["reason"] = reason
    return ClauseResult(
        "P1", "optimization preserved the triangle count", HARD,
        triangles == normalized_triangles, detail,
    )
