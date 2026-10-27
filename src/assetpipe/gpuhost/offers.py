"""Which vast.ai offers suit, and in what order.

The cheapest $/h is not the cheapest session. Every rental downloads the GPU
image and the weights (about 55 GB) at the host's own price per GB and speed,
and pays the hourly price while it does. So offers are ranked by what a typical
session is expected to cost: the hours of boot (from the download speed) plus
half an hour of work at $/h, plus the download, with a penalty for a host
that is less reliable than 0.99.
"""

from __future__ import annotations

from collections.abc import Iterable

DISK_GB = 120
# 24 GB or more, one GPU, on demand from a reliable host. Host RAM: FLUX.2
# waits in CPU memory while TRELLIS.2 works (gpu/server.py). vast.ai's units:
# gpu_ram and cpu_ram in MB, inet_down in Mb/s.
OFFER_QUERY = {
    "gpu_ram": {"gte": 23_000}, "num_gpus": {"eq": 1}, "reliability": {"gt": 0.98},
    "cuda_max_good": {"gte": 12.4}, "direct_port_count": {"gte": 1}, "inet_down": {"gte": 300},
    "disk_space": {"gte": DISK_GB}, "cpu_ram": {"gte": 48_000},
}
# Ampere and Ada only (compute capability 8.x): TRELLIS.2's pinned stack does
# not build for Blackwell (decision 0002)
ARCH_RANGE = (800, 900)
# NVIDIA's CMP cards are mining hardware sold without the usual compute
# support; vast.ai lists them among 24 GB Ampere cards
EXCLUDED_PREFIXES = ("CMP",)

DOWNLOAD_GB = 55.0  # the GPU image (24.5 GB) and the weights (about 30 GB)
FIXED_BOOT_HOURS = 6 / 60  # create, start, load and warm the models: the 24 Oct boot without its download
WORK_HOURS = 0.5  # a typical session's work after boot
RELIABLE = 0.99
SAME_CARD_WITHIN = 0.05  # a fallback may cost at most 5% more per hour


def suitable(offers: Iterable[dict]) -> list[dict]:
    """Ampere and Ada only, no mining cards."""
    low, high = ARCH_RANGE
    return [o for o in offers
            if low <= int(o.get("compute_cap") or 0) < high
            and not str(o.get("gpu_name", "")).startswith(EXCLUDED_PREFIXES)]


def boot_hours(offer: dict) -> float:
    mbps = max(float(offer.get("inet_down") or 0), 50.0)
    return FIXED_BOOT_HOURS + DOWNLOAD_GB * 8_000 / mbps / 3_600


def data_usd(offer: dict) -> float:
    return float(offer.get("inet_down_cost") or 0) * DOWNLOAD_GB


def expected_usd(offer: dict) -> float:
    """What a typical session on this offer is expected to cost."""
    cost = float(offer["dph_total"]) * (boot_hours(offer) + WORK_HOURS) + data_usd(offer)
    reliability = float(offer.get("reliability") or offer.get("reliability2") or 0)
    if reliability < RELIABLE:
        cost *= 1 + 10 * (RELIABLE - reliability)  # 0.98 costs 10% more
    return cost


def rank(offers: Iterable[dict], *, max_dph: float | None = None) -> list[dict]:
    """Suitable offers, cheapest expected session first, each with expected_usd added."""
    kept = [dict(o, expected_usd=round(expected_usd(o), 4)) for o in suitable(offers)
            if max_dph is None or float(o["dph_total"]) <= max_dph]
    return sorted(kept, key=lambda o: (o["expected_usd"], o["dph_total"]))


def same_card(gone: dict, offers: Iterable[dict], *, exclude: set[int] = frozenset()) -> dict | None:
    """The best other offer of the same GPU within SAME_CARD_WITHIN of its $/h: the fallback."""
    limit = float(gone["dph_total"]) * (1 + SAME_CARD_WITHIN)
    for offer in offers:
        if (offer["id"] != gone["id"] and offer["id"] not in exclude
                and offer.get("gpu_name") == gone.get("gpu_name")
                and float(offer["dph_total"]) <= limit):
            return offer
    return None


def describe(offer: dict) -> str:
    """One line for the command line."""
    where = offer.get("geolocation") or "?"
    return (f"{offer['id']:>9}  {offer.get('gpu_name', '?'):<10} ${float(offer['dph_total']):.3f}/h  "
            f"reliability {float(offer.get('reliability') or 0):.3f}  RAM {round(float(offer.get('cpu_ram') or 0) / 1024)} GB  "
            f"down {round(float(offer.get('inet_down') or 0))} Mb/s (~${data_usd(offer):.2f} data)  "
            f"session ~${expected_usd(offer):.2f}  {where}")
