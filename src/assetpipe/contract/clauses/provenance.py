"""Group F: provenance. Not a mesh property, but contractual: for any asset,
say where it came from and whether it can legally be shipped.

Pure like every clause: the validate stage gathers the facts from the
database into a Provenance and this only judges them.
"""

from __future__ import annotations

from dataclasses import dataclass

from assetpipe.contract.report import HARD, ClauseResult


@dataclass(frozen=True)
class Provenance:
    prompt: str | None
    seed: int | None
    provider: str | None
    provider_model_version: str | None
    output_licence: str | None
    concept_accepted: bool
    asset_accepted: bool


def f1_provenance_complete(provenance: Provenance) -> ClauseResult:
    missing = [
        name
        for name, present in (
            ("prompt", bool(provenance.prompt)),
            ("seed", provenance.seed is not None),
            ("provider", bool(provenance.provider)),
            ("provider_model_version", bool(provenance.provider_model_version)),
            ("output_licence", bool(provenance.output_licence)),
            ("concept_gate_accept", provenance.concept_accepted),
            ("asset_gate_accept", provenance.asset_accepted),
        )
        if not present
    ]
    return ClauseResult(
        "F1", "provenance complete", HARD, not missing,
        {"missing": missing, "output_licence": provenance.output_licence},
    )
