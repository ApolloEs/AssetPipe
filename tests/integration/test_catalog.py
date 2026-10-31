"""The catalog and the job page: what shipped, and where everything came from."""

from __future__ import annotations

import json
from uuid import UUID, uuid4

from sqlalchemy import Engine, text


def get(client, url: str) -> str:
    response = client.get(url)
    assert response.status_code == 200, url
    return response.get_data(as_text=True)


def another_part(engine: Engine, prompt: str) -> tuple[UUID, UUID]:
    with engine.begin() as conn:
        job = conn.execute(
            text(
                """
                INSERT INTO jobs (idempotency_key, prompt, profile, declared_size_meters,
                                  provider, seed, requested_mode)
                VALUES (gen_random_uuid()::text, :prompt, 'prop', 2, 'fixture', 7, 'single')
                RETURNING id
                """
            ),
            {"prompt": prompt},
        ).scalar_one()
        part = conn.execute(
            text(
                "INSERT INTO part_jobs (job_id, name, source_image_path) "
                "VALUES (:job, 'whole', 'x.png') RETURNING id"
            ),
            {"job": job},
        ).scalar_one()
    return job, part


# --- catalog -----------------------------------------------------------------


def test_the_catalog_lists_only_cataloged_assets(
    engine: Engine, client, job_id: UUID, part_job_id: UUID, finish_part
) -> None:
    finish_part(job_id, part_job_id, "CATALOGED")
    refused_job, refused_part = another_part(engine, "a refused barrel")
    finish_part(refused_job, refused_part, "QUARANTINED")

    html = get(client, "/catalog")
    assert "a wooden crate" in html
    assert "a refused barrel" not in html
    assert f"/jobs/{job_id}" in html
    assert "197,001 → <strong>19,399</strong>" in html
    assert "4.4 MB → <strong>301 KB</strong>" in html


def test_downloads_come_from_storage_with_a_readable_name(
    client, job_id: UUID, part_job_id: UUID, finish_part
) -> None:
    finish_part(job_id, part_job_id, "CATALOGED")

    html = get(client, "/catalog")
    stored = f"/files/tasks/{part_job_id}/1"
    assert f'href="{stored}/asset.glb" download="a-wooden-crate.glb"' in html
    assert f'href="{stored}/asset.fbx" download="a-wooden-crate.fbx"' in html
    assert f"url('{stored}/turntable.png')" in html


def test_failed_warnings_are_flagged_on_the_card(
    client, job_id: UUID, part_job_id: UUID, add_results, finish_part
) -> None:
    add_results(
        job_id, part_job_id,
        [("C5", "warning", False, {}), ("C6", "warning", True, {}), ("C1", "hard", True, {})],
    )
    finish_part(job_id, part_job_id, "CATALOGED")

    assert "warnings: C5</span>" in get(client, "/catalog")


def test_an_empty_catalog_says_so(client) -> None:
    assert "Nothing has been cataloged yet." in get(client, "/catalog")


# --- job page ----------------------------------------------------------------


def test_the_job_page_holds_the_whole_provenance(
    engine: Engine, client, job_id: UUID, part_job_id: UUID,
    record_decision, add_results, finish_part,
) -> None:
    record_decision(job_id, gate="concept", decision="regenerate")
    record_decision(
        job_id, gate="concept", decision="accept", confirmed_mode="single",
        subject={"prompt": "a wooden crate", "candidates": [{"path": "c.png"}], "chosen": "c.png"},
    )
    record_decision(
        job_id, gate="asset", decision="accept", part_job_id=part_job_id,
        subject={"raw_mesh": "r.glb", "raw_tri_count": 9, "provider_up_axis": "+Z", "up_axis": "+Y"},
    )
    add_results(job_id, part_job_id, [("C1", "hard", True, {"title": "manifold"})])
    add_results(job_id, part_job_id, [("P1", "hard", True, {"title": "triangles kept"})], stage="optimize")
    finish_part(job_id, part_job_id, "CATALOGED")
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO cost_events (job_id, part_job_id, provider, kind, quantity) "
                "VALUES (:job, :part, 'fixture', 'gpu_seconds', 12.5)"
            ),
            {"job": job_id, "part": part_job_id},
        )

    html = get(client, f"/jobs/{job_id}")
    assert "<h1>a wooden crate</h1>" in html
    assert '<dd class="mono">42</dd>' in html  # the seed
    assert "test reason" in html  # why the first concepts were turned down
    assert "concept gate: regenerate" in html and "asset gate: accept" in html
    assert "(the generator reported +Z)" in html
    assert "12.5 gpu seconds" in html
    # One table per judging run, both stages.
    assert "<strong>validate</strong>" in html and "<strong>optimize</strong>" in html
    assert "triangles kept" in html
    assert f'<model-viewer src="/files/tasks/{part_job_id}/1/asset.glb"' in html
    assert "model-viewer.min.js" in html


def test_a_job_killed_at_the_concept_gate_has_a_page(
    engine: Engine, client, job_id: UUID, record_decision
) -> None:
    record_decision(job_id, gate="concept", decision="kill")
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET status = 'KILLED' WHERE id = :id"), {"id": job_id})

    html = get(client, f"/jobs/{job_id}")
    assert "concept gate: kill" in html
    assert "Part:" not in html
    assert "model-viewer.min.js" not in html  # nothing to view, nothing loaded


def test_a_quarantined_part_shows_its_failed_run_open(
    client, job_id: UUID, part_job_id: UUID, add_results, finish_part
) -> None:
    add_results(
        job_id, part_job_id,
        [("C1", "hard", False, {"title": "manifold", "edges_shared_by_3_or_more": 4})],
    )
    finish_part(job_id, part_job_id, "QUARANTINED")

    html = get(client, f"/jobs/{job_id}")
    assert '<details class="run" open>' in html
    assert "edges shared by 3 or more" in html
    assert "model-viewer" not in html  # nothing shipped


def test_an_unknown_job_is_a_404(client) -> None:
    assert client.get(f"/jobs/{uuid4()}").status_code == 404


# --- the LOD chain (decision 0011) ---------------------------------------------------


def ship_levels(engine: Engine, part_job_id: UUID) -> str:
    stored = f"tasks/{part_job_id}/1"
    levels = [
        {"level": 1, "glb_path": f"{stored}/asset_lod1.glb", "triangles": 9536, "bytes": 160000, "texture_size": 512},
        {"level": 2, "glb_path": f"{stored}/asset_lod2.glb", "triangles": 4768, "bytes": 80000, "texture_size": 256},
    ]
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE assets SET lods = CAST(:lods AS jsonb) WHERE part_job_id = :id"),
            {"lods": json.dumps(levels), "id": part_job_id},
        )
    return f"/files/{stored}"


def test_the_job_page_switches_between_levels_and_offers_each(
    engine: Engine, client, job_id: UUID, part_job_id: UUID, add_results, finish_part
) -> None:
    add_results(job_id, part_job_id, [
        ("C1", "hard", True, {"title": "manifold"}),
        ("C1", "hard", True, {"title": "manifold"}, 2),
        ("D4", "hard", True, {"title": "LOD chain complete and decreasing"}),
    ])
    finish_part(job_id, part_job_id, "CATALOGED")
    files = ship_levels(engine, part_job_id)

    html = get(client, f"/jobs/{job_id}")
    assert "lods.js" in html
    assert f'data-src="{files}/asset_lod2.glb">LOD2 · 4,768 tris · 256 px</button>' in html
    assert 'aria-pressed="true"' in html and f'data-src="{files}/asset.glb">LOD0 · 19,399 tris' in html
    assert "3 levels:" in html and "19,399 · 9,536 · 4,768 triangles" in html
    assert f'href="{files}/asset_lod1.glb" download="a-wooden-crate_LOD1.glb"' in html
    assert "every level, as an LOD group" in html
    assert "<th>Level</th>" in html and '<td class="mono">LOD2</td>' in html  # the contract, per level


def test_an_asset_without_levels_keeps_its_single_downloads(
    client, job_id: UUID, part_job_id: UUID, finish_part
) -> None:
    finish_part(job_id, part_job_id, "CATALOGED")
    html = get(client, f"/jobs/{job_id}")
    assert "lods.js" not in html and "lod-switch" not in html
    assert 'download="a-wooden-crate.glb">Download GLB</a>' in html
    assert "<th>Level</th>" not in html


def test_the_catalog_card_counts_the_levels(
    engine: Engine, client, job_id: UUID, part_job_id: UUID, finish_part
) -> None:
    finish_part(job_id, part_job_id, "CATALOGED")
    ship_levels(engine, part_job_id)
    assert "· 3 LODs</span>" in get(client, "/catalog")
