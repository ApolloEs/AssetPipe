"""What a paid API call costs, from the prices in models.yaml.

A model the file does not price is unpriced: its cost event keeps cost_usd
NULL and the page says so. A price is never guessed.
"""

from __future__ import annotations

from typing import Any

from assetpipe.llm.config import TokenPrice, load_models

__all__ = ["TokenPrice", "api_call_cost", "load_prices"]


def load_prices() -> dict[str, TokenPrice]:
    """Prices by model id. Read once per process: a changed file takes effect at the next restart."""
    return load_models().prices()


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
