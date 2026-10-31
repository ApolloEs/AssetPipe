"""POST /assets and GET /assets/<id>, through Flask's test client and a real Postgres."""

from __future__ import annotations

import threading
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import Engine, text

from assetpipe.providers.base import ProviderCapabilities

VALID = {
    "prompt": "a rusty cannon on wheels",
    "mode": "single",
    "profile": "prop",
    "declared_size_meters": 1.8,
}


def submission(**changes) -> dict:
    body = {**VALID, "idempotency_key": str(uuid4())}
    body.update(changes)
    return {k: v for k, v in body.items() if v is not ...}  # ... removes a field


def count(engine: Engine, sql: str) -> int:
    with engine.connect() as conn:
        return conn.execute(text(sql)).scalar_one()


# --- accepting a job --------------------------------------------------------------


def test_a_valid_job_is_queued_with_its_concept_and_classify_tasks(client, engine: Engine) -> None:
    response = client.post("/assets", json=submission(seed=7))

    assert response.status_code == 201
    job = response.get_json()
    assert response.headers["Location"] == job["links"]["self"] == f"/assets/{job['id']}"
    assert (job["status"], job["mode"], job["seed"], job["provider"]) == (
        "QUEUED", "single", 7, "fixture",
    )
    assert job["declared_size_meters"] == 1.8
    # The requested profile is kept apart: the confirmed one comes from the gate
    assert (job["requested_profile"], job["profile"]) == ("prop", None)
    assert (job["classifier_status"], job["suggested_mode"], job["suggested_profile"]) == (
        "not_run", None, None,
    )
    with engine.connect() as conn:
        tasks = conn.execute(
            text("SELECT stage, status FROM tasks WHERE job_id = :id ORDER BY stage"),
            {"id": job["id"]},
        ).all()
    assert [tuple(t) for t in tasks] == [("classify", "queued"), ("concept", "queued")]


def test_the_profile_is_optional(client) -> None:
    response = client.post("/assets", json=submission(profile=...))
    assert response.status_code == 201
    assert response.get_json()["requested_profile"] is None


def test_unspecified_mode_is_accepted_but_never_defaulted(client) -> None:
    assert client.post("/assets", json=submission(mode="unspecified")).status_code == 201
    missing = client.post("/assets", json=submission(mode=...))
    assert missing.status_code == 422
    assert any("mode is required" in e for e in missing.get_json()["errors"])


def test_a_job_can_ask_for_its_own_generation_settings(client, engine: Engine) -> None:
    response = client.post("/assets", json=submission(generation={"pipeline_type": "1024_cascade"}))
    assert response.status_code == 201
    job = response.get_json()
    assert job["generation"] == {"pipeline_type": "1024_cascade"}
    with engine.connect() as conn:
        stored = conn.execute(text("SELECT generation FROM jobs WHERE id = :id"), {"id": job["id"]}).scalar_one()
    assert stored == {"pipeline_type": "1024_cascade"}


@pytest.mark.parametrize("sent", [..., None, {}])
def test_without_generation_settings_the_profile_s_apply(client, sent) -> None:
    response = client.post("/assets", json=submission(generation=sent))
    assert response.status_code == 201
    assert response.get_json()["generation"] is None  # stored NULL: the profile decides


def test_seed_is_chosen_when_omitted(client) -> None:
    job = client.post("/assets", json=submission()).get_json()
    assert isinstance(job["seed"], int) and job["seed"] >= 0


def test_get_returns_the_job_and_404s_otherwise(client) -> None:
    job = client.post("/assets", json=submission()).get_json()
    assert client.get(job["links"]["self"]).get_json()["id"] == job["id"]
    assert client.get(f"/assets/{uuid4()}").status_code == 404
    assert client.get("/assets/not-a-uuid").status_code == 404


# --- idempotency --------------------------------------------------------------------


def test_a_retry_returns_the_same_job_and_pays_nothing_twice(client, engine: Engine) -> None:
    body = submission()  # no seed: the server picks one, so a retry must not compare it
    first = client.post("/assets", json=body)
    retry = client.post("/assets", json=body)

    assert (first.status_code, retry.status_code) == (201, 200)
    assert retry.get_json()["id"] == first.get_json()["id"]
    assert count(engine, "SELECT count(*) FROM jobs") == 1
    assert count(engine, "SELECT count(*) FROM tasks") == 2  # concept and classify


@pytest.mark.parametrize(
    "change",
    [
        {"prompt": "a different prompt"}, {"declared_size_meters": 2.5}, {"seed": 8},
        {"profile": "foliage"}, {"profile": None},  # None: the same body without a profile
        {"generation": {"pipeline_type": "1024"}},  # a study's variants share everything else
    ],
)
def test_a_key_reused_for_a_different_request_is_refused(client, change: dict) -> None:
    body = submission(seed=7)
    client.post("/assets", json=body)
    response = client.post("/assets", json={**body, **change})
    assert response.status_code == 409


def test_simultaneous_duplicates_create_one_job(app, engine: Engine) -> None:
    body = submission()
    results: list[tuple[int, str]] = []
    start = threading.Barrier(4)

    def post() -> None:
        client = app.test_client()
        start.wait()  # release all four requests at once
        response = client.post("/assets", json=body)
        results.append((response.status_code, response.get_json()["id"]))

    threads = [threading.Thread(target=post) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert sorted(code for code, _ in results) == [200, 200, 200, 201]
    assert len({job_id for _, job_id in results}) == 1
    assert count(engine, "SELECT count(*) FROM jobs") == 1
    assert count(engine, "SELECT count(*) FROM tasks") == 2  # concept and classify


# --- validation ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"prompt": "   "}, "prompt is required"),
        ({"prompt": "x" * 2001}, "prompt must be at most"),
        ({"idempotency_key": ...}, "idempotency_key is required"),
        ({"mode": "kit"}, "kit mode is not available"),
        ({"mode": "both"}, "mode is required"),
        ({"profile": "hero"}, "no profile named 'hero'"),
        ({"profile": ""}, "profile must be the name of a profile"),
        ({"profile": 3}, "profile must be the name of a profile"),
        ({"profile": "../../.env"}, "invalid profile name"),
        ({"declared_size_meters": 0}, "must be greater than 0"),
        ({"declared_size_meters": -2}, "must be greater than 0"),
        ({"declared_size_meters": True}, "declared_size_meters is required"),
        ({"declared_size_meters": "2m"}, "declared_size_meters is required"),
        ({"provider": "trellis2"}, "unknown provider"),
        ({"seed": -1}, "seed must be an integer"),
        ({"seed": 2**63}, "seed must be an integer"),
        ({"seed": 1.5}, "seed must be an integer"),
        ({"generation": "1024"}, "generation must be an object"),
        ({"generation": {"pipeline_type": "1536_cascade"}}, "generation pipeline_type must be one of"),
        ({"generation": {"steps": "12"}}, "unknown generation setting 'steps'"),
    ],
)
def test_invalid_submissions_are_refused(client, engine: Engine, change: dict, message: str) -> None:
    response = client.post("/assets", json=submission(**change))
    assert response.status_code == 422
    assert any(message in e for e in response.get_json()["errors"]), response.get_json()
    assert count(engine, "SELECT count(*) FROM jobs") == 0


def test_every_problem_is_reported_at_once(client) -> None:
    response = client.post("/assets", json={"mode": "kit"})
    assert response.status_code == 422
    assert len(response.get_json()["errors"]) >= 4  # prompt, key, kit, size (profile is optional)


def test_a_provider_that_cannot_take_text_is_refused_up_front(
    client, fake_fixture_provider, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_only = ProviderCapabilities(
        text_conditioning=False, pbr_output=False, poly_target=False,
        multi_view_input=False, max_concepts=3,
    )
    monkeypatch.setattr(fake_fixture_provider, "capabilities", lambda: image_only)
    response = client.post("/assets", json=submission())
    assert response.status_code == 422
    assert any("cannot generate from a text prompt" in e for e in response.get_json()["errors"])


def test_a_body_that_is_not_json_gets_400(client) -> None:
    response = client.post("/assets", data="prompt=a cannon", content_type="text/plain")
    assert response.status_code == 400
    assert client.post("/assets", json=["not", "an", "object"]).status_code == 422


# --- files from storage -----------------------------------------------------------------


def test_files_are_served_from_storage_only(client, settings, tmp_path: Path) -> None:
    stored = settings.storage_dir / "tasks" / "t" / "1" / "raw.glb"
    stored.parent.mkdir(parents=True)
    stored.write_bytes(b"glTF")
    (tmp_path / "secret.txt").write_text("outside storage")

    served = client.get("/files/tasks/t/1/raw.glb")
    assert served.status_code == 200
    assert served.data == b"glTF"
    assert served.mimetype == "model/gltf-binary"

    for escape in ("/files/../secret.txt", "/files/%2e%2e/secret.txt", "/files/..%2fsecret.txt"):
        assert client.get(escape).status_code == 404, escape
