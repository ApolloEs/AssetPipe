"""Batches against a real Postgres: writing, idempotency, the GPU threshold, the pages (decision 0013)."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import Engine, text

from assetpipe import batches
from assetpipe.costs.report import job_costs
from assetpipe.gpuhost.policy import COLLECT, RENT, Rules, decide
from assetpipe.gpuhost.sessions import read_demand


def batch_body(**changes) -> dict:
    body = {"idempotency_key": str(uuid4()), "name": "tavern",
            "defaults": {"mode": "single", "profile": "prop", "declared_size_meters": 1.0},
            "text": "0.25; a ceramic teapot\n# skipped\na wooden barrel\n0.4; a lantern"}
    body.update(changes)
    return body


def count(engine: Engine, sql: str, **params) -> int:
    with engine.connect() as conn:
        return conn.execute(text(sql), params).scalar_one()


def job(engine: Engine, provider: str, prompt: str, key: str) -> dict:
    return {"idempotency_key": key, "prompt": prompt, "requested_mode": "single", "requested_profile": "prop",
            "declared_size_meters": 1.0, "provider": provider, "generation": None, "gate_mode": "manual"}


# --- writing ------------------------------------------------------------------------------


def test_a_batch_writes_its_jobs_and_their_tasks_in_line_order(client, engine: Engine) -> None:
    body = batch_body()
    response = client.post("/assets/batches", json=body)

    assert response.status_code == 201
    got = response.get_json()
    assert response.headers["Location"] == got["links"]["self"]
    assert (got["name"], got["line_count"]) == ("tavern", 3)
    assert [(j["line"], j["prompt"], j["declared_size_meters"]) for j in got["jobs"]] == [
        (1, "a ceramic teapot", 0.25), (3, "a wooden barrel", 1.0), (4, "a lantern", 0.4)]
    assert {j["batch_id"] for j in got["jobs"]} == {got["id"]}
    assert got["progress"] == {"done": 0, "at_gate": 0, "running": 3, "stopped": 0}
    assert count(engine, "SELECT count(*) FROM tasks t JOIN jobs j ON j.id = t.job_id WHERE j.batch_id = :id",
                 id=got["id"]) == 6  # a concept and a classify task each
    keys = [r[0] for r in _rows(engine, "SELECT idempotency_key FROM jobs ORDER BY idempotency_key")]
    assert keys == sorted(f"{body['idempotency_key']}:{n}" for n in (1, 3, 4))


def _rows(engine: Engine, sql: str, **params):
    with engine.connect() as conn:
        return conn.execute(text(sql), params).all()


def test_one_bad_line_writes_nothing(client, engine: Engine) -> None:
    response = client.post("/assets/batches", json=batch_body(text="a teapot\n0.5; \na barrel"))
    assert response.status_code == 422
    assert response.get_json()["errors"] == ["line 2: no prompt after the size"]
    assert count(engine, "SELECT count(*) FROM jobs") == count(engine, "SELECT count(*) FROM batches") == 0


def test_the_same_batch_again_is_the_same_batch(client, engine: Engine) -> None:
    body = batch_body()
    first = client.post("/assets/batches", json=body).get_json()
    again = client.post("/assets/batches", json=body)

    assert again.status_code == 200
    assert again.get_json()["id"] == first["id"]
    assert count(engine, "SELECT count(*) FROM jobs") == 3
    assert count(engine, "SELECT count(*) FROM tasks") == 6


def test_the_same_key_with_other_lines_is_a_conflict_and_writes_nothing(client, engine: Engine) -> None:
    body = batch_body()
    client.post("/assets/batches", json=body)

    changed = client.post("/assets/batches", json={**body, "text": body["text"] + "\na fourth line"})
    edited = client.post("/assets/batches", json={**body, "text": body["text"].replace("teapot", "kettle")})

    assert changed.status_code == edited.status_code == 409
    assert count(engine, "SELECT count(*) FROM jobs") == 3
    assert count(engine, "SELECT count(*) FROM jobs WHERE prompt LIKE '%kettle%'") == 0


def test_a_line_key_taken_by_another_job_refuses_the_whole_batch(client, engine: Engine) -> None:
    key = str(uuid4())
    client.post("/assets", json={"prompt": "a crate", "mode": "single", "declared_size_meters": 1,
                                 "idempotency_key": f"{key}:3"})
    response = client.post("/assets/batches", json=batch_body(idempotency_key=key))

    assert response.status_code == 409
    assert count(engine, "SELECT count(*) FROM batches") == 0
    assert count(engine, "SELECT count(*) FROM jobs") == 1


def test_a_job_submitted_alone_has_no_batch(client) -> None:
    job = client.post("/assets", json={"prompt": "a crate", "mode": "single", "declared_size_meters": 1,
                                       "idempotency_key": str(uuid4())}).get_json()
    assert job["batch_id"] is None


def test_get_batch_and_404(client) -> None:
    made = client.post("/assets/batches", json=batch_body()).get_json()
    got = client.get(made["links"]["self"])
    assert got.status_code == 200 and got.get_json()["id"] == made["id"]
    assert client.get(f"/assets/batches/{uuid4()}").status_code == 404


def test_run_now_without_a_gpu_manager_says_why(client) -> None:
    got = client.post("/assets/batches", json=batch_body(run_now=True)).get_json()
    assert got["run_now"].startswith("GPU_MANAGER_URL is not set")


# --- the collecting threshold ----------------------------------------------------------------


def test_a_batch_at_the_threshold_rents_and_a_smaller_one_counts_toward_it(engine: Engine) -> None:
    rules = Rules(batch_start=5)
    now = datetime.now(UTC)

    def submit(n: int, key: str) -> None:
        jobs = [job(engine, "trellis2", f"prompt {i}", f"{key}:{i}") for i in range(1, n + 1)]
        row, outcome = batches.submit_batch(engine, batches.Batch(key, None, {}, jobs))
        assert outcome == "created"

    submit(3, "small")
    with engine.connect() as conn:
        assert read_demand(conn).waiting == 3
        assert decide(read_demand(conn), None, now, rules).action == COLLECT
    submit(2, "second")
    with engine.connect() as conn:
        assert read_demand(conn).waiting == 5
        assert decide(read_demand(conn), None, now, rules).action == RENT


# --- pages --------------------------------------------------------------------------------------


def test_the_form_submits_a_batch_and_shows_its_page(client, engine: Engine) -> None:
    form = {"idempotency_key": str(uuid4()), "name": "props", "mode": "single", "profile": "",
            "declared_size_meters": "0.5", "text": "a teapot\n1.2; a barrel"}
    response = client.post("/jobs/batch", data=form)

    assert response.status_code == 303
    page = client.get(response.headers["Location"]).get_data(as_text=True)
    assert "Batch submitted: 2 job(s)" in page and "props" in page and "a barrel" in page
    assert count(engine, "SELECT count(*) FROM jobs WHERE requested_profile IS NULL") == 2

    again = client.post("/jobs/batch", data=form)
    assert "Already submitted" in client.get(again.headers["Location"]).get_data(as_text=True)


def test_the_form_takes_a_csv_upload(client, engine: Engine) -> None:
    data = {"idempotency_key": str(uuid4()), "mode": "single", "text": "ignored when a file is chosen",
            "csv": (io.BytesIO(b"\xef\xbb\xbfprompt,size,profile\na fern,0.4,foliage\na crate,0.6,\n"), "b.csv")}
    response = client.post("/jobs/batch", data=data, content_type="multipart/form-data")

    assert response.status_code == 303
    rows = _rows(engine, "SELECT prompt, declared_size_meters, requested_profile FROM jobs ORDER BY prompt")
    assert [tuple(r) for r in rows] == [("a crate", 0.6, None), ("a fern", 0.4, "foliage")]


def test_the_form_shows_errors_and_keeps_the_text(client, engine: Engine) -> None:
    response = client.post("/jobs/batch", data={"idempotency_key": str(uuid4()), "mode": "single",
                                                 "text": "a teapot\n0.5; a barrel"})
    page = response.get_data(as_text=True)
    assert response.status_code == 422
    assert "line 1: declared_size_meters is required" in page
    assert "0.5; a barrel" in page
    assert count(engine, "SELECT count(*) FROM jobs") == 0


def test_the_batch_list_and_the_dashboard_show_a_batch(client) -> None:
    made = client.post("/assets/batches", json=batch_body(name="tavern props")).get_json()
    for url in ("/batches", "/dashboard"):
        page = client.get(url).get_data(as_text=True)
        assert "tavern props" in page and f"/batches/{made['id']}" in page


def test_the_job_page_links_back_to_its_batch(client) -> None:
    made = client.post("/assets/batches", json=batch_body(name="tavern")).get_json()
    page = client.get(f"/jobs/{made['jobs'][1]['id']}").get_data(as_text=True)
    assert "line 3 of batch" in page and f"/batches/{made['id']}" in page


def test_the_batch_cost_is_the_sum_of_its_jobs(client, engine: Engine) -> None:
    made = client.post("/assets/batches", json=batch_body()).get_json()
    ids = [UUID(j["id"]) for j in made["jobs"]]
    with engine.begin() as conn:
        for i, job_id in enumerate(ids):
            conn.execute(
                text("INSERT INTO cost_events (job_id, provider, kind, quantity, cost_usd, detail) "
                     "VALUES (:id, 'anthropic', 'api_call', 1, :usd, CAST(:d AS jsonb))"),
                {"id": job_id, "usd": 0.001 * (i + 1), "d": json.dumps({})},
            )
        cost = batches.batch_cost(conn, ids)
        expected = sum(c.total.total for c in job_costs(conn, ids).values())
    assert abs(cost.total.total - expected) < 1e-12 and abs(expected - 0.006) < 1e-12
    assert cost.per_asset is None  # nothing cataloged yet
    assert client.get(made["links"]["self"]).get_json()["cost"]["total_usd"] == 0.006
    page = client.get(made["links"]["page"]).get_data(as_text=True)
    assert "no asset cataloged yet" in page


def test_downgrade_refuses_while_jobs_belong_to_a_batch(client, engine: Engine, test_db_url: str) -> None:
    import pytest
    from alembic import command
    from alembic.config import Config

    from assetpipe.config import PROJECT_ROOT, get_settings

    client.post("/assets/batches", json=batch_body())
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DATABASE_URL", test_db_url)
        get_settings.cache_clear()
        try:
            with pytest.raises(RuntimeError, match="cannot downgrade 0014: 3 job"):
                command.downgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "0013")
        finally:
            command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "head")
    get_settings.cache_clear()
    assert count(engine, "SELECT count(*) FROM jobs WHERE batch_id IS NOT NULL") == 3
