"""The contract's mesh clauses, in report order.

Every clause is a pure function (asset, profile, expectation) -> ClauseResult.
Provenance (F1) and format are judged from facts gathered outside the mesh,
so the validate stage calls them separately.
"""

from __future__ import annotations

from assetpipe.contract.clauses import (
    budget,
    geometry,
    kit,
    placement,
    scale,
    texturing,
)

MESH_CLAUSES = (
    *placement.CLAUSES,
    *scale.CLAUSES,
    *geometry.CLAUSES,
    *budget.CLAUSES,
    *texturing.CLAUSES,
    *kit.CLAUSES,  # a kit part only: None for a single
)
