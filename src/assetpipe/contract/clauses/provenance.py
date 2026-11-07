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
    # A job from your own image (decision 0015): the licence you declared for
    # it, "" when none was. None: the concepts were generated.
    source_licence: str | None = None


UNKNOWN_LICENCE = "NOASSERTION"  # SPDX's "no licence can be stated"


def f1_provenance_complete(provenance: Provenance) -> ClauseResult:
    """Everything needed to say where an asset came from, and under what terms.

    For an asset made from your own image, that includes the image's licence:
    NOASSERTION (unknown) counts as missing, since nothing made from it can be
    shown to be shippable.
    """
    uploaded = provenance.source_licence is not None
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
            ("source_image_licence", not uploaded or provenance.source_licence not in ("", UNKNOWN_LICENCE)),
        )
        if not present
    ]
    measured = {"missing": missing, "output_licence": provenance.output_licence}
    if uploaded:
        measured["source_licence"] = provenance.source_licence
    return ClauseResult("F1", "provenance complete", HARD, not missing, measured)
