"""Which offers suit and in what order: gpuhost.offers."""

from __future__ import annotations

from assetpipe.gpuhost import offers


def offer(id: int, dph: float, *, cap: int = 860, gpu: str = "RTX 3090", down: float = 900,
          data: float = 0.002, reliability: float = 0.995) -> dict:
    return {"id": id, "dph_total": dph, "compute_cap": cap, "gpu_name": gpu, "inet_down": down,
            "inet_down_cost": data, "reliability": reliability, "cpu_ram": 65536}


def test_only_ampere_or_ada_and_no_mining_cards() -> None:
    kept = offers.suitable([offer(1, 0.2), offer(2, 0.2, cap=1200), offer(3, 0.2, gpu="CMP 170HX"),
                            offer(4, 0.2, cap=750), offer(5, 0.2, cap=890, gpu="RTX 4090")])
    assert [o["id"] for o in kept] == [1, 5]


def test_cheap_per_hour_but_dear_to_download_ranks_below() -> None:
    # 0.04 $/GB on 55 GB is $2.20 of data: the 0.30 $/h host wins
    cheap_hour = offer(1, 0.22, data=0.04)
    fair = offer(2, 0.30, data=0.001)
    assert [o["id"] for o in offers.rank([cheap_hour, fair])] == [2, 1]


def test_a_slow_download_costs_hours_of_boot() -> None:
    slow, fast = offer(1, 0.30, down=300), offer(2, 0.31, down=3000)
    assert offers.boot_hours(slow) > offers.boot_hours(fast)
    assert [o["id"] for o in offers.rank([slow, fast])] == [2, 1]


def test_less_reliable_hosts_pay_a_penalty() -> None:
    assert offers.expected_usd(offer(1, 0.3, reliability=0.981)) > offers.expected_usd(offer(1, 0.3))


def test_max_dph_drops_dearer_offers_and_rank_adds_the_expected_cost() -> None:
    ranked = offers.rank([offer(1, 0.25), offer(2, 0.45)], max_dph=0.4)
    assert [o["id"] for o in ranked] == [1]
    assert ranked[0]["expected_usd"] == round(offers.expected_usd(offer(1, 0.25)), 4)


def test_the_fallback_is_the_same_card_within_five_percent() -> None:
    gone = offer(1, 0.300)
    listed = [gone, offer(2, 0.310, gpu="RTX 4090"), offer(3, 0.320), offer(4, 0.314), offer(5, 0.312)]
    assert offers.same_card(gone, listed)["id"] == 4  # the first in rank order within 0.315
    assert offers.same_card(gone, listed, exclude={4})["id"] == 5
    assert offers.same_card(gone, [gone, offer(3, 0.320)]) is None
