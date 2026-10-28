"""What a paid API call costs, from prices.yaml at the project root.

A model the file does not list is unpriced: its cost event keeps cost_usd
NULL and the page says so. A price is never guessed.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from assetpipe.config import PROJECT_ROOT

PRICES_FILE = PROJECT_ROOT / "prices.yaml"


class PricesError(Exception):
    """prices.yaml is malformed."""


@dataclass(frozen=True)
class TokenPrice:
    input_per_mtok: float
    output_per_mtok: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1_000_000


def parse_prices(raw: str) -> dict[str, TokenPrice]:
    data = yaml.safe_load(raw) or {}
    if not isinstance(data, dict):
        raise PricesError("prices.yaml must map model names to prices")
    prices = {}
    for model, entry in data.items():
        try:
            price = TokenPrice(float(entry["input_per_mtok"]), float(entry["output_per_mtok"]))
        except (KeyError, TypeError, ValueError):
            raise PricesError(f"{model}: needs numeric input_per_mtok and output_per_mtok") from None
        if price.input_per_mtok < 0 or price.output_per_mtok < 0:
            raise PricesError(f"{model}: a price cannot be negative")
        prices[str(model)] = price
    return prices


@cache
def load_prices(path: Path = PRICES_FILE) -> dict[str, TokenPrice]:
    """Read once per process: a changed file takes effect at the next restart."""
    return parse_prices(path.read_text(encoding="utf-8"))


def api_call_cost(
    model: str, input_tokens: int, output_tokens: int, prices: dict[str, TokenPrice] | None = None,
) -> tuple[float | None, dict[str, Any]]:
    """(dollars or None when unpriced, the detail stored with the event)."""
    prices = load_prices() if prices is None else prices
    detail: dict[str, Any] = {"model": model, "input_tokens": input_tokens, "output_tokens": output_tokens}
    price = prices.get(model)
    if price is None:
        return None, detail
    detail |= {"in_per_mtok": price.input_per_mtok, "out_per_mtok": price.output_per_mtok}
    return price.cost(input_tokens, output_tokens), detail
