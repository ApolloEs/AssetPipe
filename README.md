# Asset pipeline

Turns a text prompt into a 3D asset that satisfies a written, machine-checkable
contract: concept images → human concept gate → mesh → human asset gate →
normalize (Blender) → validate (the contract) → optimize (gltfpack) → catalog.

Phase 1 runs on a fixture provider: pre-made CC0 assets with the typical
defects of generator output applied (`fixtures/dirty.py`), so the whole
pipeline works without a GPU.

## Running with Docker

Requires Docker Desktop. The **first build needs the internet** (it downloads
Blender 5.2.2, gltfpack 1.3 and glTF-Validator 2.0.0-dev.3.10, each checked
against a pinned SHA-256). After that, everything runs offline.

```powershell
copy .env.example .env            # then set POSTGRES_PW (and change ports if taken)
docker compose up -d              # builds the image the first time, then starts everything
```

Open http://127.0.0.1:8000 (or your `FLASK_RUN_PORT`) and choose **New job**.
Or submit one through the API:

```powershell
$body = @{ prompt = "a rusty cannon"; mode = "single";
           declared_size_meters = 1.8; idempotency_key = "try-1" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/assets -ContentType "application/json" -Body $body
```

`profile` (`prop`, `foliage`) is optional, and so is a definite mode (`unspecified`
is accepted). Then decide at the concept gate and the asset gate in the browser.

### The classifier

Every job is classified from its prompt alone, before any GPU work, beside the
concept stage. It suggests a mode and a profile; the concept gate pre-selects
what the submitter asked for, otherwise the suggestion, and a human confirms
both. With `ANTHROPIC_API_KEY` set the worker asks `claude-haiku-5-5`; without
one it matches the profiles' `keywords`. A failed classifier only means nothing
is pre-selected. The dashboard shows how often each classifier version agreed
with the gate.

### What's in the browser

- **Dashboard** (`/`): what waits at each gate, queue depth per stage, which
  workers are alive, quarantined parts with the clauses that refused them, dead
  tasks with their errors, contract results per clause, classifier agreement
  (shown from 30 jobs), cost. Refreshes every 15 seconds.
- **Catalog** (`/catalog`): every asset that passed, with a turntable that spins
  on hover, before/after numbers, and GLB and FBX downloads.
- **Job page** (`/jobs/<id>`): one job's whole provenance: prompt, seed,
  provider and model version, every gate decision and its reason, each contract
  run clause by clause, the tasks and their errors, cost, and the shipped model.
- **New job** (`/jobs/new`): the submission form. The same rules as `POST /assets`;
  a double click or a resubmit returns the job already made.
- **Concept gate** and **asset gate**: the two human decisions.

| Command | What it does |
|---|---|
| `docker compose up -d --scale worker=3` | run three workers |
| `docker compose logs -f worker` | follow the workers |
| `docker compose stop worker` | stop workers gracefully: a running stage finishes first |
| `docker compose down` | stop everything; the database and files are kept |
| `docker compose down -v` | stop everything **and delete** the database and files |
| `docker compose build` | rebuild the image after code changes |

Services: `postgres`; `migrate` (brings the schema to the newest migration, then
exits); `web` (gunicorn, the API and both gates); `worker` (runs the stages).
Generated files live in the `storage` volume, served by the web app under `/files/`.

The containers do not use the tool paths or `DATABASE_URL` from `.env`; those
are for running on this machine without Docker (see `.env.example`).
