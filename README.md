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

`profile` is optional (see Profiles below), and so is a definite mode (`unspecified`
is accepted). Then decide at the concept gate and the asset gate in the browser.

### Profiles

A profile is the set of rules an asset must meet, one file in `profiles/`
(decision 0014 added the last four):

| Profile | For | Triangles | Texture | LODs | Origin | Front |
|---|---|---|---|---|---|---|
| `prop` | floor-standing solids: crate, barrel, chair | 20k | 1024 | 3 | base centre | optional |
| `foliage` | trees and plants from leaf cards (C1, C4 relaxed) | 20k | 1024 | 3 | base centre | optional |
| `vehicle` | car, truck, boat, plane, on its wheels or supports | 40k | 2048 | 4 | base centre | required |
| `character` | character or creature, neutral pose, no rig | 30k | 2048 | 3 | between the feet | required |
| `handheld` | sword, axe, hammer, torch, standing handle down | 8k | 1024 | 3 | the grip | required |
| `small_item` | food, bottle, book, coin | 5k | 512 | 3 | base centre | optional |

- **Staging.** A profile may add a phrase to the concept prompt (`staging:`),
  e.g. a character "standing in a neutral pose, arms and legs held clear of the
  body". It is used when the job names its profile, and on any round after the
  first when the classifier suggested it.
- **The front.** The asset gate shows the raw mesh from four sides, a quarter
  turn apart; pick the view that shows its front, and normalize turns that side
  to face +Z. Where the front is required (A3), nothing is pre-checked unless
  the judge named one. The views are stood up by the generator's up direction.
- **The grip.** A handheld item's origin is the middle of its handle, found as
  the narrowest stretch of its lower part. With no clear handle the origin goes
  to the base and warning A1g says so.

### The classifier

Every job is classified from its prompt alone, before any GPU work, beside the
concept stage. It suggests a mode and a profile; the concept gate pre-selects
what the submitter asked for, otherwise the suggestion, and a human confirms
both. The worker asks the model `models.yaml` gives the `classifier` role
(`claude-haiku-5-5` as shipped, with `prompts/classifier.md`) when that model's
key is set; without one it matches the profiles' `keywords`. A failed classifier
only means nothing is pre-selected. The dashboard shows how often each
classifier version agreed with the gate.

### Models and prompts

`models.yaml` lists the models and gives each role one: `classifier`,
`concept_judge` and `asset_judge`. A model is any Claude model (`backend:
anthropic`) or anything that speaks `/chat/completions` (`backend:
openai_compatible` with a `base_url`: OpenAI, OpenRouter, a local Ollama, vLLM
or LM Studio), with its price. Each role's prompt is a file in `prompts/`. A
role's version (model, prompt file and a hash of its text) is stored with every
answer, so editing a prompt starts a new agreement record by itself. Restart the
worker after an edit.

### The judge at the gates (decision 0012)

Each job has a gate mode, chosen on New job (`GATE_MODE` by default):
- **manual:** you decide, as before.
- **suggest:** the judge's choice is pre-selected and its reason shown; you
  confirm. If nobody has decided when the rented GPU's gate grace runs out,
  its confident, unflagged suggestions are applied, so the rental keeps working.
- **auto:** the judge decides when confident and unflagged. It waits for you
  otherwise, and the gate says why. Auto is offered only for a judge you
  switched on (`auto: true` in `models.yaml`).

The judge never kills a job or rejects an asset. It may regenerate on its own
at most `JUDGE_MAX_REGENERATES` times per gate (default 1). The asset judge
sees four views of the raw mesh, which the asset gate shows too.

Before trusting a judge, replay your own past decisions through it (paid; the
report goes to `storage/eval/`):

    uv run --env-file .env python -m assetpipe.judge.eval --role concept_judge --model haiku
    uv run --env-file .env python -m assetpipe.judge.eval --role asset_judge --model sonnet --limit 20

The dashboard counts how often you agreed with each judge version in suggest
mode.

### Batches (decision 0013)

**New job → Many prompts at once** (`/jobs/batch`) takes one prompt per line,
with shared settings (mode, profile, gate mode, default size, provider):

    0.25; a ceramic teapot
    1.2; a wooden barrel
    a potted fern            <- takes the default size

Lines starting with `#` are skipped. A CSV upload works too: a header row with
`prompt` and optionally `size`, `profile`, `seed`. Each line is checked like a
job submitted alone; one invalid line refuses the whole batch, with the line
named, and nothing is stored. Resubmitting the same form returns the batch
already made. As JSON:

    curl -X POST localhost:8000/assets/batches -H 'Content-Type: application/json' -d '{
      "idempotency_key": "tavern-1", "name": "tavern",
      "defaults": {"mode": "single", "declared_size_meters": 1, "gate_mode": "suggest"},
      "text": "0.25; a ceramic teapot
a wooden barrel"}'

A batch's prompts count toward `GPU_BATCH_START` like any others, so a batch at
least that big rents at once. "Start the GPU now" (`"run_now": true`) presses
Run now as well.

The batch's page (`/batches/<id>`) shows progress, the total cost and the cost
per shipped asset, contract results per clause, the judge's agreement, and a
contact sheet of turntables. **Review** opens the gates filtered to the batch,
one job at a time, with keys: `1`–`9` pick a candidate, `a` accepts, `r`
regenerates (type a reason, then Ctrl+Enter), `n`/`p` skip and go back, `?`
lists them all. After each decision the next job opens. Any gate page takes
`?batch=<id>` and `?focus=1`.

### From your own image (decision 0015)

**New job → From your own image** takes a PNG or JPEG (up to 20 MB): a photo,
a drawing, a found image. No concepts are drawn. The image is the job's one
candidate at the concept gate, where you confirm the mode and profile as
usual, and then it is meshed like any concept. A busy background is fine,
because TRELLIS.2 removes it. The prompt is still required, as a short
description ("a brass oil lantern"): the classifier and the judge read it,
and Edit and Other views draw from it with the image.

- **Where it came from:** you declare its origin (your own, someone else's
  under a licence, or unknown), its licence as an SPDX identifier, and, for
  CC BY, the attribution. The asset keeps the generator's licence; the
  image's licence is recorded beside it, on the job page and in the catalog.
  `NOASSERTION` (unknown) is accepted, but the contract's F1 then quarantines
  the asset.
- **At the gate:** there is no Regenerate, since it would replace your image.
  Edit redraws from it, and your image stays candidate 1. Back from the asset
  gate without an instruction returns straight to your image.
- **The GPU:** the job waits at the concept gate without counting toward
  `GPU_BATCH_START`. It needs the GPU only once accepted, or for an Edit.
- **Files:** the image is stored once under `storage/uploads/`, as a PNG
  with its EXIF rotation applied, its metadata stripped, and at most 2048 px
  on a side.

As JSON, with the image base64-encoded:

    curl -X POST localhost:8000/assets -H 'Content-Type: application/json' -d '{
      "idempotency_key": "lantern-1", "prompt": "a brass oil lantern", "mode": "single",
      "declared_size_meters": 0.4, "provider": "trellis2",
      "image": {"data": "'"$(base64 -w0 lantern.jpg)"'", "origin": "own", "licence": "LicenseRef-Own-Work"}}'

Batches take prompts only.

### What's in the browser

- **Dashboard** (`/`): what waits at each gate, queue depth per stage, which
  workers are alive, quarantined parts with the clauses that refused them, dead
  tasks with their errors, contract results per clause, classifier agreement
  (shown from 30 jobs), and dollars per stage, per day and per GPU session.
  Refreshes every 15 seconds.
- **Catalog** (`/catalog`): every asset that passed, with a turntable that spins
  on hover, before/after numbers, its number of LODs, what it cost, and GLB and
  FBX downloads.
- **Job page** (`/jobs/<id>`): one job's whole provenance: prompt, seed,
  provider and model version, every gate decision and its reason, each contract
  run clause by clause, the tasks and their errors, what it and each asset cost,
  and the shipped model.
- **New job** (`/jobs/new`): the submission form, from a prompt or from your
  own image. The same rules as `POST /assets`; a double click or a resubmit
  returns the job already made.
- **Batches** (`/batches`, `/jobs/batch`): many prompts at once, and each batch's
  progress and cost (above).
- **Concept gate** and **asset gate**: the two human decisions, filtered to a
  batch and one at a time when you want.
- **Studies** (`/studies`): the same prompts made with different generation
  settings, side by side (below).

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

### What ships

Each cataloged asset is a chain of detail levels, set per profile by `lods:`
in `profiles/*.yaml` (decision 0011):

| File | What it is |
|---|---|
| `asset.glb` | LOD0: the profile's whole triangle budget and texture size. The catalog's turntable shows this one. |
| `asset_lod1.glb`, `asset_lod2.glb`, … | the cheaper levels: 50% and 25% of LOD0's triangles (a vehicle adds 12.5%). Each is LOD0 simplified by meshoptimizer (the simplifier inside gltfpack), unwrapped again and baked from the full-detail mesh at half the texture size of the level above. A level that would fall under 200 triangles is not made. |
| `asset.fbx` | every level in one file: an empty `asset` holding `asset_LOD0`, `asset_LOD1`, … |

Every level is judged by the contract as LOD0 is, apart from placement (A1
origin, B1 size): a level keeps LOD0's origin and scale. A hard failure on any
level quarantines the asset, with the level named. Clause D4 then checks the
chain: each level within 10% of its target, fewer triangles than the level
above, its texture size halved, and inside LOD0's bounding box, with no side
more than 5% of the size short of it.

In an engine:
- **Unity** builds an LOD Group from the FBX's `_LOD0`, `_LOD1`, … names on
  import.
- **Unreal** reads the FBX's LOD group as the static mesh's LODs when *Import
  Mesh LODs* is ticked in the FBX import options. Check that LOD0 is the
  detailed one after import: Unreal has been reported to swap LOD0 and LOD1.
- **Anything else**: import the GLBs one per level.

The job page switches its viewer between the levels and offers each GLB on its own.

## Real generation on a rented GPU

The `trellis2` provider makes concept images with FLUX.2 [klein] 4B and meshes with
TRELLIS.2, on a GPU rented from vast.ai (a 24 GB card; see decision 0004). The
GPU's server listens only on the rented machine itself; it is reached through an
SSH tunnel, so nothing is exposed.

The `gpu-manager` service rents on demand (decision 0007): when trellis2 work
waits it rents a card, boots it, and releases it once nothing has needed it for
a while. Nobody has to type a rental command.

1. In `.env` (see `.env.example`): `HF_TOKEN`, `VAST_API_KEY`, `GPU_IMAGE`,
   `GPU_URL=http://gpu-manager:8100`, `GPU_MANAGER_URL=http://gpu-manager:8101`
   and `SECRET_KEY`. The SSH key whose public half is on your vast.ai account is
   read from `%USERPROFILE%\.ssh\vast_ed25519`, or `VAST_SSH_KEY`.
2. `docker compose up -d` (the GPU services start with the rest). The New job form now offers `trellis2`,
   and the dashboard has a GPU panel.
3. **Collecting.** Nothing is rented until `GPU_BATCH_START` prompts (default 1)
   wait for the GPU. Then the best offer (expected cost of a session, download
   included) is rented, and the server is ready about 13 minutes later. Prompts
   submitted meanwhile, or while it runs, go to the same GPU.
4. **Releasing.** After `GPU_IDLE_MINUTES` (10) with nothing for the GPU, or
   `GPU_GATE_GRACE_MINUTES` (15) when only gates wait, the instance is destroyed,
   and the manager waits until vast.ai no longer lists it.
5. **The dashboard's buttons.** **Run now** rents straight away, whatever the count.
   **Choose a card** lists live offers and rents your pick in one request, falling
   back to the same card within 5% if someone took it first. **Release now**
   releases. If jobs are using or waiting for the GPU, it asks first. Those jobs
   are then held: they rent no new GPU by themselves, and run on the next one,
   when you press Run now or Choose a card, or new work arrives.
7. **Fixing what the generator got wrong (decision 0008).** The mesh is built from
   one image and guesses what it hides, so check that every part shows.
   - **Concept gate:** **Edit** redraws a candidate as an instruction says. It is
     good for appearance and parts, e.g. "thicker legs", but it does not change
     the camera angle. **Other views** draws back, side and top of a candidate;
     any image can be accepted.
   - **Asset gate:** **Regenerate** can mesh another image at `1024` or
     `1024_cascade`, for thin parts. **Back to the concept gate** starts a new
     round, edited from this image or from an amended prompt.
8. **Cancelling.** The catalog lists every job in progress, at any step. Tick
   jobs to cancel them, with an optional reason; each job page has a Cancel
   button too. A cancelled job's running work stops at once.
6. Stopping the manager (`docker compose stop gpu-manager`, or `down`) destroys
   what it rented. When it starts, it adopts an instance it rented before, and
   destroys any other.

**What it costs (decision 0009).** Each GPU task's dollars are its seconds × the
session's $/h. A session's charge is vast.ai's credit before minus after. What
it cost beyond its tasks' own time (boot, download, idle, storage) is shared
among the jobs it served, by their GPU-seconds. A job's assets add up to the job,
and a session's jobs to what it was charged. Classifier and judge calls are priced
from `models.yaml`; a model without a price there shows as unpriced.

Optional caps are unset by default, so no limit is written in code:
`GPU_MAX_DPH`, `GPU_DAILY_BUDGET_USD` and `GPU_MAX_SESSION_HOURS`.

By hand, without the manager: `uv run python gpu/rent.py offers | up --offer ID … |
wait | status | down`, with the same `.env`. If the manager is running, it adopts
what `up` rents.

The prebuilt image: `uv run python gpu/rent.py build-image --repo <you>/assetpipe-gpu
--push` (after `docker login`) builds `gpu/Dockerfile` here, no GPU needed, tags it
with the commit and pushes it; then set `GPU_IMAGE` in `.env`. It holds no weights
and no secrets. The published one is `apolloes/assetpipe-gpu`. A build compiles for
about half an hour with 4 jobs, the most a 16 GB Docker VM survives, and makes a
24.5 GB image, 3.7 GB of it on top of the PyTorch base. Docker's disk needs that
much room, so keep it on a drive with space (Docker Desktop: Resources, Advanced,
Disk image location).

**Resolution (decision 0010).** TRELLIS.2 runs at `512`, `1024` or `1024_cascade`.
The setting a mesh gets is the first of these that names one:
1. an asset-gate Regenerate that chose one;
2. the job's own, from the New job form's Advanced or `"generation":
   {"pipeline_type": "1024"}` in `POST /assets`;
3. its profile's, `generation: trellis2: pipeline_type` in `profiles/*.yaml`;
4. `TRELLIS_PIPELINE_TYPE`, `512` by default.

Every profile uses `512` (decision 0010). In the study the finer settings sampled
4–5× the faces, but the 20k-triangle budget decimated that detail away and the
meshes fragmented more, at up to 4× the GPU time. If you try a finer setting,
prefer `1024_cascade`: it was faster than `1024` for the same detail.

The asset gate and the job page show what each mesh was made with: the setting,
where it came from, how many faces TRELLIS.2 sampled before simplifying, and the
peak VRAM. `.env.example` lists the signs that call for a finer setting, and the cost.

### Studies

A study makes the same prompts once per variant of the generation settings, each
prompt with one fixed seed, so the concepts match and only the setting differs:

```
uv run python -m assetpipe.study submit studies/resolution.yaml --provider fixture   # a free rehearsal
uv run python -m assetpipe.study submit studies/resolution.yaml                      # the real run
```

It submits through `POST /assets` like any client, so submitting again creates
nothing. At each row's concept gates pick the same candidate (the page checks),
and accept every asset so all of them reach the contract. `/studies/<name>` then
shows one row per prompt and one column per variant: the concept picked, the
setting used, triangles from TRELLIS.2's sampler to what shipped, mesh GPU time
and dollars, the job's total, C5, C6, E5, the file size and the turntable, each
compared with the first column, plus medians per profile. **Look closer** shows a
row's meshes side by side with linked cameras. `/studies/<name>.json` has the same
figures.

## Credits

TRELLIS.2 (MIT), FLUX.2 [klein] 4B (Apache 2.0), BiRefNet (MIT), Built with
DINOv3 (DINOv3 License), CuMesh and FlexGEMM (MIT), Blender (GPL), gltfpack
(MIT), Khronos glTF-Validator (Apache 2.0), Kenney asset packs (CC0).

TRELLIS.2's GLB export used nvdiffrast (NVIDIA Source Code License: research
and evaluation only) for its UV rasterization. The GPU image replaces it with
`gpu/uvraster.py`, plain PyTorch, and installs neither nvdiffrast nor nvdiffrec,
so new `trellis2` assets carry `GENERATED_OUTPUT_LICENCE` (decision 0006).
Assets made before that keep `LicenseRef-Evaluation-Only` (decision 0005).
