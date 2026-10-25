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

## Real generation on a rented GPU

The `trellis2` provider makes concept images with FLUX.2 [klein] 4B and meshes with
TRELLIS.2, on a GPU rented from vast.ai (a 24 GB card; see decision 0004). The
GPU's server listens only on the rented machine itself; the worker reaches it
through an SSH tunnel, so nothing is exposed.

1. Set `HF_TOKEN` in `.env` (see `.env.example`), and set up the vast.ai CLI once
   (`uv tool install vastai --with pip-system-certs`, `vastai set api-key …`).
2. `uv run python gpu/rent.py offers`: the cheapest suitable machines (free).
3. `uv run python gpu/rent.py up --offer ID [ID …]`: billing starts. With
   `GPU_IMAGE` set (the prebuilt image, below) the server is up about 11–13
   minutes after `up` starts, mostly weights and model loading; otherwise the
   full setup takes 12–25. `uv run python gpu/rent.py wait`
   follows it.
4. `docker compose --profile gpu up -d`, with `GPU_URL=http://gpu-tunnel:8100` in
   `.env`: the New job form now offers `trellis2`.
5. **`uv run python gpu/rent.py down` when done**: destroys the machine and confirms
   nothing is billing. An instance left running costs money by the hour.

The prebuilt image: `uv run python gpu/rent.py build-image --repo <you>/assetpipe-gpu
--push` (after `docker login`) builds `gpu/Dockerfile` here, no GPU needed, tags it
with the commit and pushes it; then set `GPU_IMAGE` in `.env`. It holds no weights
and no secrets. The published one is `apolloes/assetpipe-gpu`. A build compiles for
about half an hour with 4 jobs, the most a 16 GB Docker VM survives, and makes a
24.5 GB image, 3.7 GB of it on top of the PyTorch base. Docker's disk needs that
much room, so keep it on a drive with space (Docker Desktop: Resources, Advanced,
Disk image location).

`TRELLIS_PIPELINE_TYPE` picks TRELLIS.2's resolution: `512` by default, and
`1024_cascade` when thin parts go missing, fine detail looks lumpy, or an asset
will be seen up close (`.env.example` lists the signs and the cost).

## Credits

TRELLIS.2 (MIT), FLUX.2 [klein] 4B (Apache 2.0), BiRefNet (MIT), Built with
DINOv3 (DINOv3 License), CuMesh and FlexGEMM (MIT), Blender (GPL), gltfpack
(MIT), Khronos glTF-Validator (Apache 2.0), Kenney asset packs (CC0).

TRELLIS.2's GLB export used nvdiffrast (NVIDIA Source Code License: research
and evaluation only) for its UV rasterization. The GPU image replaces it with
`gpu/uvraster.py`, plain PyTorch, and installs neither nvdiffrast nor nvdiffrec,
so new `trellis2` assets carry `GENERATED_OUTPUT_LICENCE` (decision 0006).
Assets made before that keep `LicenseRef-Evaluation-Only` (decision 0005).
