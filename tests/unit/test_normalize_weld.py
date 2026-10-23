"""normalize.py mirrors the contract's weld distance: it runs inside Blender
and cannot import the contract, so a test keeps the two from drifting apart."""

from __future__ import annotations

import re

from assetpipe.config import PROJECT_ROOT
from assetpipe.contract.asset import WELD_DECIMALS


def test_normalize_welds_at_least_as_coarsely_as_the_contract() -> None:
    source = (PROJECT_ROOT / "blender" / "normalize.py").read_text(encoding="utf-8")
    mirrored = float(re.search(r"^CONTRACT_WELD_M = ([0-9.e-]+)$", source, re.M).group(1))
    assert mirrored == 10.0 ** -WELD_DECIMALS
