"""The browser form at /jobs/new: the same rules and the same idempotency as POST /assets."""

from __future__ import annotations

import re
from uuid import uuid4

from sqlalchemy import Engine, text

VALID = {
    "prompt": "a rusty cannon on wheels",
    "mode": "single",
    "profile": "prop",
    "declared_size_meters": "1.8",
}


def form(**changes) -> dict:
    body = {**VALID, "idempotency_key": str(uuid4()), **changes}
    return {k: v for k, v in body.items() if v is not ...}  # ... removes a field


def jobs(engine: Engine) -> list:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT id, prompt, requested_profile, requested_mode, seed FROM jobs")
        ).all()


def key_in(page: str) -> str:
    return re.search(r'name="idempotency_key" value="([^"]+)"', page).group(1)


def test_the_form_lists_every_profile_and_defaults_no_mode(client) -> None:
    page = client.get("/jobs/new").get_data(as_text=True)
    assert 'name="profile" value="foliage"' in page and 'name="profile" value="prop"' in page
    # Only "let the classifier suggest" is pre-checked: never a mode
    assert re.findall(r'name="(\w+)" value="(\w*)"\s*checked', page) == [("profile", "")]
    assert len(key_in(page)) == 36
    assert "cannon-mobile" in page  # the fixture provider's hint
    assert 'name="provider"' not in page  # one provider: nothing to choose


def test_a_valid_form_creates_the_job_and_shows_its_page(client, engine: Engine) -> None:
    response = client.post("/jobs/new", data=form(seed="7"))

    assert response.status_code == 303
    (job,) = jobs(engine)
    assert response.headers["Location"] == f"/jobs/{job.id}"
    assert (job.prompt, job.requested_profile, job.requested_mode, job.seed) == (
        "a rusty cannon on wheels", "prop", "single", 7,
    )
    with engine.connect() as conn:
        stages = conn.execute(text("SELECT stage FROM tasks ORDER BY stage")).scalars().all()
    assert stages == ["classify", "concept"]
    assert "Job submitted" in client.get(response.headers["Location"]).get_data(as_text=True)


def test_a_resolution_chosen_on_the_form_is_the_job_s_setting(client, engine: Engine) -> None:
    assert client.post("/jobs/new", data=form(pipeline_type="1024")).status_code == 303
    assert client.post("/jobs/new", data=form(pipeline_type="")).status_code == 303
    with engine.connect() as conn:
        stored = conn.execute(text("SELECT generation FROM jobs ORDER BY created_at")).scalars().all()
    assert stored == [{"pipeline_type": "1024"}, None]  # empty: as the profile says


def test_no_profile_leaves_it_to_the_classifier(client, engine: Engine) -> None:
    assert client.post("/jobs/new", data=form(profile="", mode="unspecified")).status_code == 303
    (job,) = jobs(engine)
    assert (job.requested_profile, job.requested_mode) == (None, "unspecified")


def test_an_invalid_form_lists_every_error_and_keeps_the_values(client, engine: Engine) -> None:
    sent = form(prompt="  a crate  ", mode=..., declared_size_meters="big", seed="x")
    response = client.post("/jobs/new", data=sent)

    assert response.status_code == 422
    page = response.get_data(as_text=True)
    for message in ("mode is required", "declared_size_meters is required", "seed must be an integer"):
        assert message in page
    assert ">  a crate  </textarea>" in page  # what was typed, kept
    assert key_in(page) == sent["idempotency_key"]  # nothing stored, so the key is still unused
    assert jobs(engine) == []


def test_submitting_the_same_form_twice_makes_one_job(client, engine: Engine) -> None:
    sent = form()
    first = client.post("/jobs/new", data=sent)
    again = client.post("/jobs/new", data=sent)

    assert first.status_code == again.status_code == 303
    assert first.headers["Location"] == again.headers["Location"]
    assert len(jobs(engine)) == 1
    assert "Already submitted" in client.get(again.headers["Location"]).get_data(as_text=True)


def test_an_edited_resubmit_gets_a_fresh_key_and_makes_nothing(client, engine: Engine) -> None:
    sent = form()
    client.post("/jobs/new", data=sent)
    response = client.post("/jobs/new", data={**sent, "prompt": "a different prompt"})

    assert response.status_code == 409
    page = response.get_data(as_text=True)
    (job,) = jobs(engine)
    assert f"already submitted as job {job.id}" in page
    assert key_in(page) != sent["idempotency_key"]
    assert "a different prompt</textarea>" in page

    # Submitting that page again is a new job
    assert client.post("/jobs/new", data={**sent, "prompt": "a different prompt",
                                          "idempotency_key": key_in(page)}).status_code == 303
    assert len(jobs(engine)) == 2


def test_the_nav_and_the_empty_dashboard_link_to_the_form(client) -> None:
    page = client.get("/dashboard").get_data(as_text=True)
    assert page.count('href="/jobs/new"') == 2
