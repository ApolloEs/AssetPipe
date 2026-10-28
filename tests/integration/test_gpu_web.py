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


def gpu_job(engine):
    """A trellis2 job with a queued concept task: it waits for the GPU."""
    from sqlalchemy import text

    with engine.begin() as conn:
        job_id = conn.execute(text(
            "INSERT INTO jobs (idempotency_key, prompt, profile, declared_size_meters, provider, seed, requested_mode) "
            "VALUES (gen_random_uuid()::text, 'a lamp', 'prop', 0.5, 'trellis2', 1, 'single') RETURNING id")).scalar_one()
        conn.execute(text("INSERT INTO tasks (stage, job_id) VALUES ('concept', :j)"), {"j": job_id})
    return job_id


def test_release_with_gpu_work_asks_first(client, manager, engine) -> None:
    gpu_job(engine)
    page = client.post("/gpu/release").get_data(as_text=True)
    assert "Release the GPU while jobs are active?" in page and "a lamp" in page
    assert manager.posted == []


def test_keep_waiting_releases_with_the_hold(client, manager, engine) -> None:
    gpu_job(engine)
    assert client.post("/gpu/release", data={"confirm": "hold"}).status_code == 303
    assert manager.posted == [("/release", {"hold": True})]


def test_choose_jobs_to_cancel_releases_then_lists_them(client, manager, engine) -> None:
    job_id = gpu_job(engine)
    reply = client.post("/gpu/release", data={"confirm": "cancel"})
    assert reply.status_code == 303 and "/catalog/active?ids=" + str(job_id) in reply.headers["Location"]
    assert manager.posted == [("/release", {"hold": True})]
    assert "a lamp" in client.get(reply.headers["Location"]).get_data(as_text=True)


def test_release_without_gpu_work_needs_no_confirmation(client, manager) -> None:
    assert client.post("/gpu/release").status_code == 303
    assert manager.posted == [("/release", {"hold": False})]


def test_the_catalog_lists_jobs_in_progress_and_cancels_the_ticked_ones(client, engine) -> None:
    from sqlalchemy import text

    keep, drop = gpu_job(engine), gpu_job(engine)
    page = client.get("/catalog").get_data(as_text=True)
    assert "In progress" in page and f'value="{keep}"' in page and f'value="{drop}"' in page
    reply = client.post("/jobs/cancel", data={"job_id": [str(drop)], "reason": "not needed", "next": "/catalog"},
                        follow_redirects=True)
    assert "Cancelled 1 job(s)" in reply.get_data(as_text=True)
    with engine.connect() as conn:
        rows = dict(conn.execute(text("SELECT id, status FROM jobs")).all())
    assert rows[drop] == "KILLED" and rows[keep] == "QUEUED"
    assert "not needed" in client.get(f"/jobs/{drop}").get_data(as_text=True)
    assert "Cancel job" not in client.get(f"/jobs/{drop}").get_data(as_text=True)
    assert "Cancel job" in client.get(f"/jobs/{keep}").get_data(as_text=True)
