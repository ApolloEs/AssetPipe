"""vast.ai's REST calls, against a fake transport: no account, no money."""

from __future__ import annotations

import pytest

from assetpipe.gpuhost.vast import (
    LABEL,
    OfferGone,
    Vast,
    VastAuthError,
    VastError,
    create_payload,
    path,
)


class FakeTransport:
    """Answers (status, body) by "METHOD /path" prefix, in order; records every call."""

    def __init__(self, answers: dict[str, list]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, str, dict | None]] = []

    def __call__(self, method: str, url: str, body: dict | None) -> tuple[int, object]:
        self.calls.append((method, url, body))
        for key, queue in self.answers.items():
            if f"{method} {url}".startswith(key):
                return queue.pop(0) if len(queue) > 1 else queue[0]
        raise AssertionError(f"unexpected call {method} {url}")


PAYLOAD = create_payload("someone/assetpipe-gpu:abc", disk_gb=120, onstart="touch /root/.no_auto_tmux")


def test_the_create_payload_is_the_clis() -> None:
    assert PAYLOAD["image"] == "someone/assetpipe-gpu:abc"
    assert PAYLOAD["label"] == LABEL
    assert PAYLOAD["cancel_unavail"] is True  # a taken offer is refused, not queued
    assert PAYLOAD["runtype"] == "ssh_direc ssh_proxy"
    assert PAYLOAD["disk"] == 120 and PAYLOAD["client_id"] == "me"


def test_a_running_contract_is_returned() -> None:
    fake = FakeTransport({"PUT /api/v0/asks/7/": [(200, {"success": True, "new_contract": 58})]})
    assert Vast(fake).create(7, PAYLOAD) == 58
    assert fake.calls[0][2] is PAYLOAD


def test_an_offer_refused_outright_is_gone() -> None:
    fake = FakeTransport({"PUT": [(400, {"success": False, "error": "no_such_ask", "msg": "not available"})]})
    with pytest.raises(OfferGone):
        Vast(fake).create(7, PAYLOAD)
    assert [c[0] for c in fake.calls] == ["PUT"]  # nothing to destroy


def test_a_contract_that_did_not_start_is_destroyed_at_once() -> None:
    fake = FakeTransport({
        "PUT": [(200, {"success": False, "new_contract": 55})],
        "DELETE /api/v0/instances/55/": [(200, {"success": True})],
    })
    with pytest.raises(OfferGone, match="destroyed"):
        Vast(fake).create(7, PAYLOAD)
    assert fake.calls[-1][:2] == ("DELETE", "/api/v0/instances/55/")


@pytest.mark.parametrize("answer", [(401, {"detail": "bad key"}),
                                    (404, {"success": False, "error": "auth_error", "msg": "Invalid user key"})])
def test_a_refused_key_says_so(answer) -> None:
    with pytest.raises(VastAuthError, match="VAST_API_KEY"):
        Vast(FakeTransport({"GET": [answer]})).user()


def test_other_errors_carry_the_reply() -> None:
    with pytest.raises(VastError, match="answered 500"):
        Vast(FakeTransport({"GET": [(500, {"error": "boom"})]})).instance(1)


def test_offers_ask_for_on_demand_with_our_storage_cheapest_first() -> None:
    fake = FakeTransport({"POST /api/v0/bundles/": [(200, {"offers": [{"id": 1}]})]})
    assert Vast(fake).search_offers({"num_gpus": {"eq": 1}}, storage_gb=120) == [{"id": 1}]
    query = fake.calls[0][2]
    assert query["type"] == "on-demand" and query["allocated_storage"] == 120
    assert query["order"] == [["dph_total", "asc"]]
    assert query["rentable"] == {"eq": True} and query["num_gpus"] == {"eq": 1}


def test_instances_follow_every_page() -> None:
    fake = FakeTransport({"GET /api/v1/instances/": [
        (200, {"instances": [{"id": 1}], "next_token": "t"}),
        (200, {"instances": [{"id": 2}], "next_token": None}),
    ]})
    assert [i["id"] for i in Vast(fake).instances()] == [1, 2]
    assert "after_token=t" in fake.calls[1][1]


def test_a_missing_instance_is_none() -> None:
    assert Vast(FakeTransport({"GET": [(200, {"instances": None})]})).instance(9) is None


def test_query_values_are_json_encoded_like_the_cli() -> None:
    assert path("/instances/3/", owner="me") == "/api/v0/instances/3/?owner=me"
    assert path("/api/v1/instances/", limit=25) == "/api/v1/instances/?limit=25"
