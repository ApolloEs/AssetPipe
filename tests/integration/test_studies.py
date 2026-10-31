"""The study pages against a real Postgres: jobs submitted through POST /assets
with study keys, then carried to the states a study run leaves them in."""

from __future__ import annotations

import json
from uuid import UUID

import pytest
from PIL import Image
from sqlalchemy import Engine, text

from assetpipe.config import Settings
from assetpipe.study import parse_study, submissions

STUDY = parse_study({
    "name": "resolution",
    "provider": "trellis2",
    "variants": {"512": {"pipeline_type": "512"}, "1024_cascade": {"pipeline_type": "1024_cascade"}},
    "prompts": [
        {"prompt": "a wooden chair", "profile": "prop", "size": 0.95, "seed": 11},
        {"prompt": "a small fern", "profile": "foliage", "size": 0.5, "seed": 12},
    ],
})


def png(settings: Settings, stored: str, colour: tuple[int, int, int]) -> str:
    path = settings.storage_dir / stored
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), colour).save(path)
    return stored


@pytest.fixture
def jobs(client) -> dict[tuple[int, str], UUID]:
    """The study submitted as a fixture rehearsal: (row, variant) -> job id."""
    found = {}
    for key, body in submissions(STUDY, "fixture"):
        response = client.post("/assets", json=body)
        assert response.status_code == 201, response.get_json()
        found[(key.row, key.variant)] = UUID(response.get_json()["id"])
    # A job outside the study, which no study page may show
    client.post("/assets", json={**body, "idempotency_key": "not-a-study", "generation": None})
    return found


@pytest.fixture
def meshed(engine: Engine, settings: Settings, jobs, finish_part, add_results):
    """Concepts picked and meshed. Row 1 picked the same image in both columns:
    512 cataloged, 1024_cascade quarantined. Row 2 picked different images, and
    its 1024_cascade part waits at the asset gate."""

    def make(job_id: UUID, colour, pick: int, made: dict, seconds: float, usd: float) -> UUID:
        candidates = [{"path": png(settings, f"tasks/{job_id}/c/concept-{i}.png", (i * 40, 0, 0)), "seed": 11 + i}
                      for i in range(4)]
        chosen = png(settings, f"tasks/{job_id}/c/concept-{pick}.png", colour)
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE jobs SET status = 'IN_PROGRESS', profile = requested_profile, "
                    "concept_paths = CAST(:c AS jsonb), selected_concept_path = :chosen WHERE id = :id"
                ),
                {"c": json.dumps(candidates), "chosen": chosen, "id": job_id},
            )
            part_id = conn.execute(
                text(
                    """
                    INSERT INTO part_jobs (job_id, name, source_image_path, status, raw_mesh_path,
                                           raw_tri_count, raw_up_axis, mesh_generation)
                    VALUES (:job, 'whole', :chosen, 'ASSET_REVIEW', :raw, 30012, '+Y', CAST(:made AS jsonb))
                    RETURNING id
                    """
                ),
                {"job": job_id, "chosen": chosen, "raw": f"tasks/{job_id}/m/raw.glb", "made": json.dumps(made)},
            ).scalar_one()
            task = conn.execute(
                text(
                    "INSERT INTO tasks (stage, job_id, part_job_id, status, attempts, finished_at) "
                    "VALUES ('mesh', :job, :part, 'succeeded', 1, now()) RETURNING id"
                ),
                {"job": job_id, "part": part_id},
            ).scalar_one()
            conn.execute(
                text(
                    "INSERT INTO cost_events (job_id, part_job_id, task_id, provider, kind, quantity, cost_usd) "
                    "VALUES (:job, :part, :task, 'fixture', 'gpu_seconds', :s, :usd)"
                ),
                {"job": job_id, "part": part_id, "task": task, "s": seconds, "usd": usd},
            )
        return part_id

    made = {"source": "job", "seed": 11, "target_triangles": 30000, "peak_vram_gb": 10.0}
    chair_512 = make(jobs[(1, "512")], (200, 100, 50), 1,
                     {**made, "pipeline_type": "512", "sampled_faces": 800_000}, 40.0, 0.005)
    chair_1024 = make(jobs[(1, "1024_cascade")], (200, 100, 50), 1,
                      {**made, "pipeline_type": "1024_cascade", "sampled_faces": 2_400_000}, 100.0, 0.0125)
    fern_512 = make(jobs[(2, "512")], (0, 150, 0), 0, {**made, "pipeline_type": "512"}, 30.0, 0.004)
    make(jobs[(2, "1024_cascade")], (0, 20, 200), 2, {**made, "pipeline_type": "1024_cascade"}, 90.0, 0.011)

    finish_part(jobs[(1, "512")], chair_512, "CATALOGED")
    finish_part(jobs[(1, "1024_cascade")], chair_1024, "QUARANTINED")
    finish_part(jobs[(2, "512")], fern_512, "CATALOGED")
    add_results(jobs[(1, "512")], chair_512, [
        ("C5", "warning", False, {"open_edges": 190}), ("C6", "warning", False, {"components": 8}),
        ("E5", "warning", True, {"used_share": 0.30}),
        # A cheaper level's rows: a study compares LOD0, so these must never show
        ("C5", "warning", True, {"open_edges": 3}, 1), ("E5", "warning", True, {"used_share": 0.11}, 1),
    ])
    add_results(jobs[(1, "1024_cascade")], chair_1024, [
        ("C5", "warning", True, {"open_edges": 12}), ("C6", "warning", False, {"components": 10}),
        ("E5", "warning", True, {"used_share": 0.42}), ("D3", "hard", True, {"bytes": 5_100_000}),
        ("B1", "hard", False, {"measured": 1.2}),
    ])
    return {"chair_512": chair_512, "chair_1024": chair_1024}


def test_the_index_lists_each_study_per_provider(client, jobs) -> None:
    page = client.get("/studies").get_data(as_text=True)
    assert page.count("/studies/resolution?provider=fixture") == 1
    assert "0 of 4" in page  # none finished yet
    assert "not-a-study" not in page


def test_the_json_pairs_the_columns_and_compares_with_the_first(client, meshed) -> None:
    response = client.get("/studies/resolution.json")
    assert response.status_code == 200
    study = response.get_json()
    assert (study["provider"], study["variants"]) == ("fixture", ["512", "1024_cascade"])
    chair, fern = study["rows"]
    assert (chair["prompt"], chair["profile"], chair["pick"], fern["pick"]) == (
        "a wooden chair", "prop", "identical", "differs",
    )
    first, second = chair["cells"]["512"], chair["cells"]["1024_cascade"]
    assert first["pick"]["index"] == second["pick"]["index"] == 1
    assert (first["mesh_seconds"], first["open_edges"], first["texture_used"]) == (40.0, 190, 0.30)
    assert first["triangles"] == {"sampled": 800_000, "raw": 197001, "normalized": None, "shipped": 19399}
    assert (first["bytes"], first["bytes_shipped"], first["files"]["turntable"]) == (
        301000, True, f"tasks/{meshed['chair_512']}/1/turntable.png",
    )
    # The quarantined column: the normalized size, and the clause that refused it
    assert (second["bytes"], second["bytes_shipped"], second["failed"]) == (5_100_000, False, ["B1"])
    assert second["vs_first"] == {
        "mesh_seconds": "×2.5", "mesh_usd": "×2.5", "sampled_faces": "×3.0", "peak_vram_gb": "×1.0",
        "open_edges": "-178", "components": "+2", "texture_used": "+12 pts", "bytes": "×16.9",
    }
    assert "vs_first" not in first
    assert fern["cells"]["1024_cascade"]["part_status"] == "ASSET_REVIEW"
    prop = next(t for t in study["summary"] if t["profile"] == "prop")
    medians = {m["key"]: m["medians"] for m in prop["metrics"]}
    assert medians["mesh_seconds"] == {"512": 40.0, "1024_cascade": 100.0}


def test_the_page_shows_every_cell_and_where_each_waits(client, meshed) -> None:
    response = client.get("/studies/resolution?provider=fixture")
    assert response.status_code == 200
    page = response.get_data(as_text=True)
    assert "1. a wooden chair" in page and "2. a small fern" in page
    assert ">identical<" in page and ">differs<" in page
    assert "(×2.5)" in page and "(-178)" in page
    assert "at the asset gate" in page
    assert "1024_cascade (the job&#39;s setting) · 2.4M faces sampled · 10.0 GB VRAM" in page
    assert "failed B1" in page
    assert "Look closer" in page and 'data-raw="/files/tasks/' in page


def test_a_study_still_at_the_concept_gate_waits(client, jobs) -> None:
    study = client.get("/studies/resolution.json").get_json()
    assert [row["pick"] for row in study["rows"]] == ["waiting", "waiting"]
    cell = study["rows"][0]["cells"]["512"]
    assert (cell["status"], cell["part_id"], cell["asked"]) == ("QUEUED", None, {"pipeline_type": "512"})
    assert client.get("/studies/resolution").status_code == 200


@pytest.mark.parametrize("url", [
    "/studies/nothing-here", "/studies/resolution?provider=trellis2", "/studies/Bad_Name",
    "/studies/nothing-here.json",
])
def test_unknown_studies_are_404(client, jobs, url: str) -> None:
    assert client.get(url).status_code == 404


def test_the_nav_links_the_studies(client) -> None:
    assert 'href="/studies"' in client.get("/studies").get_data(as_text=True)


def test_resubmitting_a_study_creates_nothing(client, engine: Engine, jobs) -> None:
    for _, body in submissions(STUDY, "fixture"):
        assert client.post("/assets", json=body).status_code == 200
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM jobs")).scalar_one() == 5  # 4 and the outsider
