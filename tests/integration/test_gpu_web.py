"""The dashboard's GPU panel and buttons, with a fake gpu-manager."""

from __future__ import annotations

from dataclasses import replace

import pytest

from assetpipe.web import gpu as gpu_web


class FakeManager:
    def __init__(self, rent_result: dict | None = None, *, down: bool = False) -> None:
        self.posted: list[tuple[str, dict | None]] = []
        self.rent_result = rent_result or {"ok": True, "offer": {"gpu_name": "RTX 3090", "dph_total": 0.3},
                                           "seconds_to_contract": 1.4, "gone": 0}
        self.down = down

    def get(self, path, timeout=3.0):
        if self.down:
            raise gpu_web.ManagerUnavailable("the gpu-manager does not answer")
        if path == "/offers":
            return {"offers": [{"id": 7, "gpu_name": "RTX 3090"}], "age_seconds": 1.0}
        return {"action": "collect", "reason": "0 of 1 waiting: collecting", "checks_ok": True}

    def post(self, path, body=None, timeout=5.0):
        if self.down:
            raise gpu_web.ManagerUnavailable("the gpu-manager does not answer")
        self.posted.append((path, body))
        return self.rent_result if path == "/rent" else {"ok": True}


@pytest.fixture
def manager(app, monkeypatch) -> FakeManager:
    fake = FakeManager()
    monkeypatch.setattr(gpu_web, "manager", lambda: fake)
    services = app.extensions["assetpipe"]
    app.extensions["assetpipe"] = replace(
        services, settings=replace(services.settings, gpu_manager_url="http://gpu-manager:8101"))
    return fake


def test_the_panel_shows_the_phase_and_the_reason(client, manager) -> None:
    page = client.get("/dashboard").get_data(as_text=True)
    assert "0 of 1" in page and "0 of 1 waiting: collecting" in page
    assert "Run now" in page and "Choose a card" in page


def test_the_panel_is_hidden_without_a_manager(client) -> None:
    assert 'id="gpu-h"' not in client.get("/dashboard").get_data(as_text=True)


def test_run_now_and_release_ask_the_manager(client, manager) -> None:
    assert client.post("/gpu/run-now").status_code == 303
    assert client.post("/gpu/release").status_code == 303
    assert [p for p, _ in manager.posted] == ["/run-now", "/release"]


def test_a_pick_goes_straight_to_the_manager_with_the_fallback_choice(client, manager) -> None:
    reply = client.post("/gpu/rent", data={"offer_id": "7", "fallback": "on"}, follow_redirects=True)
    assert manager.posted == [("/rent", {"offer_id": 7, "fallback": True})]
    assert "contract in 1.4 s" in reply.get_data(as_text=True)


def test_a_refused_pick_says_why(client, manager) -> None:
    manager.rent_result = {"ok": False, "error": "the offer was gone, and no fallback within 5%"}
    reply = client.post("/gpu/rent", data={"offer_id": "7"}, follow_redirects=True)
    assert manager.posted == [("/rent", {"offer_id": 7, "fallback": False})]
    assert "no fallback within 5%" in reply.get_data(as_text=True)


def test_an_unreachable_manager_is_named_not_crashed_on(client, manager) -> None:
    manager.down = True
    page = client.get("/dashboard").get_data(as_text=True)
    assert "does not answer" in page
    assert client.get("/gpu/offers.json").status_code == 503
