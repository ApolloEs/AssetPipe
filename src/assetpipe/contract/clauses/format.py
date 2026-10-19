"""The format clause: what Khronos glTF-Validator says about the file.

The validator itself runs as a subprocess in the stage; this only reads its
JSON report, so it stays a pure function like every other clause. Run again
after gltfpack (addendum 7), which is why it is not tied to one stage.
"""

from __future__ import annotations

from typing import Any

from assetpipe.contract.report import HARD, ClauseResult

SEVERITIES = {0: "error", 1: "warning", 2: "info", 3: "hint"}
SHOWN_MESSAGES = 10


def format_clause(report: dict[str, Any]) -> ClauseResult:
    issues = report.get("issues", {})
    errors = int(issues.get("numErrors", 0))
    messages = [
        {
            "severity": SEVERITIES.get(m.get("severity"), m.get("severity")),
            "code": m.get("code"),
            "pointer": m.get("pointer"),
            "message": m.get("message"),
        }
        for m in issues.get("messages", [])
        if m.get("severity", 3) <= 1  # errors and warnings; infos and hints are noise here
    ][:SHOWN_MESSAGES]
    return ClauseResult(
        "format", "valid glTF 2.0 (Khronos glTF-Validator)", HARD, errors == 0,
        {
            "errors": errors,
            "warnings": int(issues.get("numWarnings", 0)),
            "validator_version": report.get("validatorVersion"),
            "messages": messages,
        },
    )
