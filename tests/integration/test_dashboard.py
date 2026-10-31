"""The dashboard: queue depth, workers, refusals and rates, read from the tables."""

from __future__ import annotations

import json
import re
from uuid import UUID

from sqlalchemy import Engine, text

from assetpipe.queue.tasks import NewTask, enqueue, register_worker, stop_worker
from assetpipe.web.dashboard import MIN_REPORTED


def page(client) -> str:
    response = client.get("/dashboard")
    assert response.status_code == 200
    return response.get_data(as_text=True)


def section(html: str, heading_id: str) -> str:
    """The HTML of one dashboard section, so a test looks only where it means to."""
    start = html.index(f'id="{heading_id}"')
    return html[start : html.index("</section>", start)]


def chart_data(html: str) -> dict:
    match = re.search(r'<script type="application/json" id="chart-data">(.*?)</script>', html, re.S)
    assert match, "the page embeds its chart data"
    return json.loads(match.group(1))


def add_jobs(engine: Engine, n: int, **columns: str) -> None:
    """n more jobs with the given extra column values (classifier tests)."""
    names = ", ".join(columns)
    values = ", ".join(f":{name}" for name in columns)
    with engine.begin() as conn:
        conn.execute(
            text(
                f"""
                INSERT INTO jobs (idempotency_key, prompt, profile, declared_size_meters,
                                  provider, seed, requested_mode{', ' + names if names else ''})
                SELECT gen_random_uuid()::text, 'job ' || i, 'prop', 1, 'fixture', i,
                       'unspecified'{', ' + values if values else ''}
                FROM generate_series(1, :n) AS i
                """
            ),
            {"n": n, **columns},
        )


# --- tests -------------------------------------------------------------------


def test_the_front_page_is_the_dashboard(client) -> None:
    response = client.get("/")
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/dashboard")


def test_an_empty_system_renders(client) -> None:
    html = page(client)
    assert "Nothing is quarantined." in html
    assert "No dead tasks." in html
    assert "No jobs yet." in html
    assert "No worker has run in the last day." in html
    assert chart_data(html)["clauses"]["labels"] == []


def test_queue_depth_per_stage(engine: Engine, client, job_id: UUID, part_job_id: UUID) -> None:
    with engine.begin() as conn:
        for _ in range(2):
            enqueue(conn, NewTask("normalize", job_id, part_job_id))
        delayed = enqueue(conn, NewTask("mesh", job_id, part_job_id))
        dead = enqueue(conn, NewTask("validate", job_id, part_job_id))
        conn.execute(
            text("UPDATE tasks SET run_after = now() + interval '5 minutes' WHERE id = :id"),
            {"id": delayed},
        )
        conn.execute(
            text(
                "UPDATE tasks SET status = 'dead', attempts = 3, finished_at = now(), "
                "last_error = 'RuntimeError: blender crashed' WHERE id = :id"
            ),
            {"id": dead},
        )

    html = page(client)
    queue = chart_data(html)["queue"]
    by_stage = {
        stage: (ready, delayed, leased)
        for stage, ready, delayed, leased in zip(
            queue["labels"], queue["ready"], queue["delayed"], queue["leased"]
        )
    }
    assert by_stage["normalize"] == (2, 0, 0)
    assert by_stage["mesh"] == (0, 1, 0)
    assert by_stage["concept"] == (0, 0, 0)  # every stage is listed, even an empty one

    dead_section = section(html, "dead-h")
    assert "RuntimeError: blender crashed" in dead_section
    assert f"/jobs/{job_id}" in dead_section


def test_a_quarantined_part_shows_the_hard_clauses_that_refused_it(
    client, job_id: UUID, part_job_id: UUID, add_results, finish_part
) -> None:
    add_results(
        job_id,
        part_job_id,
        [
            ("C1", "hard", False, {"title": "manifold", "edges_shared_by_3_or_more": 4}),
            ("C5", "warning", False, {"title": "watertight", "open_edges": 12}),
            ("B1", "hard", True, {"title": "matches declared size"}),
        ],
    )
    finish_part(job_id, part_job_id, "QUARANTINED")

    quarantine = section(page(client), "quarantine-h")
    assert "a wooden crate" in quarantine
    assert f"/jobs/{job_id}" in quarantine
    assert "C1" in quarantine and "edges shared by 3 or more" in quarantine
    # A failed warning or a passed clause is not why it was refused.
    assert "C5" not in quarantine
    assert "B1" not in quarantine


def test_workers_read_alive_presumed_dead_or_stopped(engine: Engine, client) -> None:
    with engine.begin() as conn:
        register_worker(conn, "worker-alive", "host", 1)
        register_worker(conn, "worker-silent", "host", 2)
        register_worker(conn, "worker-stopped", "host", 3)
        register_worker(conn, "worker-long-gone", "host", 4)
        register_worker(conn, "worker-killed-long-ago", "host", 5)  # never deregistered
        stop_worker(conn, "worker-stopped")
        stop_worker(conn, "worker-long-gone")
        # Longer ago than one lease (3 s in the test settings).
        conn.execute(
            text("UPDATE workers SET last_seen_at = now() - interval '1 minute' WHERE id = 'worker-silent'")
        )
        conn.execute(
            text(
                "UPDATE workers SET last_seen_at = now() - interval '2 days' "
                "WHERE id IN ('worker-long-gone', 'worker-killed-long-ago')"
            )
        )

    workers = section(page(client), "workers-h")
    rows = {
        worker: state
        for worker, state in re.findall(
            r'<td class="mono">([\w-]+)</td>\s*<td><span class="badge[^"]*">([^<]+)</span>', workers
        )
    }
    assert rows == {
        "worker-alive": "alive",
        "worker-silent": "presumed dead",
        "worker-stopped": "stopped",
    }  # workers last seen days ago are history, stopped or not


def test_clause_results_count_runs_under_the_current_contract_only(
    client, job_id: UUID, part_job_id: UUID, add_results
) -> None:
    add_results(job_id, part_job_id, [("C1", "hard", False, {}), ("C5", "warning", False, {})])
    add_results(job_id, part_job_id, [("C1", "hard", True, {}), ("C5", "warning", True, {})])
    add_results(job_id, part_job_id, [("C1", "hard", False, {})], contract_version="0")

    clauses = chart_data(page(client))["clauses"]
    counts = dict(zip(clauses["labels"], zip(clauses["passed"], clauses["failed_hard"], clauses["failed_warning"])))
    assert counts == {"C1": (1, 1, 0), "C5": (1, 0, 1)}


def test_a_relaxed_clause_is_counted_apart_from_its_hard_runs(
    client, job_id: UUID, part_job_id: UUID, add_results
) -> None:
    add_results(job_id, part_job_id, [("C1", "hard", False, {})])
    add_results(
        job_id, part_job_id, [("C1", "warning", False, {"relaxed_by_profile": "foliage"})],
        profile="foliage",
    )

    clauses = chart_data(page(client))["clauses"]
    assert clauses["labels"] == ["C1"]
    assert (clauses["failed_hard"], clauses["failed_warning"]) == ([1], [1])


def test_the_cheaper_levels_are_counted_on_their_own_rows(
    client, job_id: UUID, part_job_id: UUID, add_results
) -> None:
    """A clause that fails only on LOD1 or LOD2 shows apart from LOD0's runs (decision 0011)."""
    add_results(job_id, part_job_id, [
        ("E2", "hard", True, {}), ("E2", "hard", False, {}, 1), ("E2", "hard", True, {}, 2),
    ])

    clauses = chart_data(page(client))["clauses"]
    counts = dict(zip(clauses["labels"], zip(clauses["passed"], clauses["failed_hard"])))
    assert counts == {"E2": (1, 0), "E2 (LOD1+)": (1, 1)}


def test_a_quarantine_names_the_level_that_failed(
    client, job_id: UUID, part_job_id: UUID, add_results, finish_part
) -> None:
    add_results(job_id, part_job_id, [
        ("B1", "hard", True, {"title": "longest side matches declared size"}),
        ("B1", "hard", False, {"title": "longest side matches declared size"}, 2),
    ])
    finish_part(job_id, part_job_id, "QUARANTINED")

    quarantine = section(page(client), "quarantine-h")
    assert '<strong class="mono">B1 (LOD2)</strong>' in quarantine
    assert '<strong class="mono">B1</strong>' not in quarantine  # LOD0 passed


def test_classifier_agreement_is_withheld_until_there_are_enough_jobs(engine: Engine, client) -> None:
    ran = {
        "classifier_status": "ok", "classifier_version": "v1", "confirmed_mode": "single",
        "suggested_profile": "prop",
    }
    add_jobs(engine, MIN_REPORTED - 2, suggested_mode="single", **ran)
    add_jobs(engine, 1, suggested_mode="kit", **ran)  # one disagreement
    add_jobs(engine, 5)  # never classified: not in any denominator

    html = section(page(client), "classifier-h")
    assert f"{MIN_REPORTED - 1} jobs, too few to report" in html
    assert "%</strong>" not in html  # no percentage anywhere, promotions included
    assert "not run: 5" in html

    add_jobs(engine, 1, suggested_mode="single", **ran)
    html = section(page(client), "classifier-h")
    # 29 of 30 agreed on the mode, all 30 on the profile
    assert f"mode <strong>97%</strong> of {MIN_REPORTED} jobs" in html
    assert f"profile <strong>100%</strong> of {MIN_REPORTED} jobs" in html


def test_each_classifier_version_has_its_own_rate(engine: Engine, client) -> None:
    for version, n in (("v1", MIN_REPORTED), ("v2", 3)):
        add_jobs(
            engine, n, suggested_mode="single", suggested_profile="prop", classifier_status="ok",
            classifier_version=version, confirmed_mode="single",
        )

    html = section(page(client), "classifier-h")
    assert f"<strong>100%</strong> of {MIN_REPORTED} jobs" in html
    assert "3 jobs, too few to report" in html


def test_a_suggestion_still_awaiting_the_gate_is_not_counted(engine: Engine, client) -> None:
    add_jobs(
        engine, 2, suggested_mode="single", suggested_profile="prop", classifier_status="ok",
        classifier_version="v1",
    )

    html = section(page(client), "classifier-h")
    assert "No job has both a suggestion and a decision at the gate yet." in html
    assert "suggested: 2" in html


def test_the_profile_rate_counts_profiles_changed_at_the_gate(engine: Engine, client) -> None:
    ran = {
        "classifier_status": "ok", "classifier_version": "v1", "confirmed_mode": "single",
        "suggested_mode": "single",
    }
    add_jobs(engine, MIN_REPORTED - 3, suggested_profile="prop", **ran)
    add_jobs(engine, 3, suggested_profile="foliage", **ran)  # the gate chose prop instead

    html = section(page(client), "classifier-h")
    assert f"mode <strong>100%</strong> of {MIN_REPORTED} jobs" in html
    assert f"profile <strong>90%</strong> of {MIN_REPORTED} jobs" in html


def test_recent_jobs_show_a_requested_profile_until_the_gate(engine: Engine, client) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO jobs (idempotency_key, prompt, requested_profile, declared_size_meters,
                                  provider, seed, requested_mode)
                VALUES ('k', 'a fern', 'foliage', 1, 'fixture', 1, 'single')
                """
            )
        )
    recent = section(page(client), "recent-h")
    assert 'foliage <span class="muted">requested</span>' in recent


def test_recent_jobs_show_the_task_they_wait_on(
    engine: Engine, client, job_id: UUID, part_job_id: UUID
) -> None:
    with engine.begin() as conn:
        enqueue(conn, NewTask("normalize", job_id, part_job_id))

    recent = section(page(client), "recent-h")
    assert "a wooden crate" in recent
    assert "normalize" in recent and "queued" in recent


def test_cost_totals(engine: Engine, client, job_id: UUID, part_job_id: UUID) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO cost_events (job_id, part_job_id, provider, kind, quantity)
                VALUES (:job, :part, 'fixture', 'gpu_seconds', 12.5),
                       (:job, NULL, 'fixture', 'image_generation', 4)
                """
            ),
            {"job": job_id, "part": part_job_id},
        )

    cost = section(page(client), "cost-h")
    # Recorded outside any task: still counted, under no stage
    assert '<td>(no task)</td>' in cost
    assert '<td class="num">12.5</td>' in cost  # GPU-seconds
    assert '<td class="num">4</td>' in cost     # images


def test_the_nav_counts_what_waits_at_each_gate(engine: Engine, client, job_id: UUID) -> None:
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET status = 'CONCEPT_REVIEW' WHERE id = :id"), {"id": job_id})

    html = page(client)
    assert 'aria-label="1 waiting"' in html
