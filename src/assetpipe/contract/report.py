"""Clause results and the verdict they add up to.

Two severities (spec 7.1): a failed hard clause quarantines the asset; a
failed warning lets it through, flagged on the dashboard. The validator
reports and never repairs: these types only describe what was measured.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

HARD = "hard"
WARNING = "warning"


@dataclass(frozen=True)
class ClauseResult:
    clause: str  # "B1": the spec's group letter and number
    title: str  # what the clause promises, in a few words
    severity: str  # HARD or WARNING
    passed: bool
    # What was measured and what was expected, so a failure explains itself
    # without anyone rerunning the check. Stored in validation_results.detail.
    detail: dict[str, Any] = field(default_factory=dict)
    # Which level of the LOD chain was judged: 0 is the asset itself, and the
    # clauses about the whole asset (D4, F1). Stored in validation_results.lod.
    lod: int = 0

    @property
    def label(self) -> str:
        """The clause, and its level when it is not LOD0: "C1 (LOD2)"."""
        return self.clause if self.lod == 0 else f"{self.clause} (LOD{self.lod})"


@dataclass(frozen=True)
class Verdict:
    results: tuple[ClauseResult, ...]

    @property
    def failed_hard(self) -> tuple[ClauseResult, ...]:
        return tuple(r for r in self.results if r.severity == HARD and not r.passed)

    @property
    def failed_warnings(self) -> tuple[ClauseResult, ...]:
        return tuple(r for r in self.results if r.severity == WARNING and not r.passed)

    @property
    def quarantined(self) -> bool:
        return bool(self.failed_hard)

    def summary(self) -> str:
        if self.quarantined:
            failed = ", ".join(
                f"{r.clause} {r.title}" + (f" (LOD{r.lod})" if r.lod else "") for r in self.failed_hard
            )
            return f"quarantined: {failed}"
        if self.failed_warnings:
            flagged = ", ".join(r.label for r in self.failed_warnings)
            return f"passed with warnings: {flagged}"
        return "passed"
