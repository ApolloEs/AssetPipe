# 0004: Real generation runs behind an SSH tunnel, one model at a time

Status: accepted, 23 Oct 2026. Builds on 0002 (the GPU host) and the spike.

## Context

The pipeline had to reach two models (FLUX.2 [klein] 4B for concept images,
TRELLIS.2 for meshes) running on a GPU rented by the hour, while the queue,
database and storage stay on this machine. The card has 24 GB; the two models
need about 13 GB and over 15 GB.

## Decision

- **An inference server on the GPU host** (`gpu/server.py`, standard library
  HTTP), listening on the instance's own loopback only. The worker reaches it
  through an SSH tunnel (the `gpu-tunnel` compose service). Nothing is exposed
  to the internet, and the SSH key is the only credential. The worker does not
  join the queue from the cloud, so lease fencing and file cleanup stay as they
  are.
- **One request at a time, one model on the card.** FLUX.2 runs with model CPU
  offload, so it holds no GPU memory between requests. TRELLIS.2 keeps the card
  while it works. A lock serializes requests, so a job may wait for another's,
  and the provider's timeouts allow for that.
- **One provider, `trellis2`,** does both stages: a job names one provider. It
  exists only when `GPU_URL` is set. Its model version names every component's
  exact revision, the TRELLIS.2 setting and the concept prompt template's
  version, so a job's provenance says precisely what made it.
- **Concept prompts are wrapped** for image-to-3D: one whole object, centred, on
  a plain light background. The wrapping is versioned like a model.
- **The mesh stage asks for 1.5× the profile's triangle budget.** TRELLIS.2's own
  exporter decimates cleanly, so normalize trims a third instead of 90%, the cut
  that tore real meshes.
- **`TRELLIS_PIPELINE_TYPE` defaults to `512`.** Switch to `1024_cascade` when:
  - **thin parts go missing:** railings, straps, chair spindles, rope, fingers
  - **fine surface detail is lumpy,** or the baked normal map looks flat close up
  - **an asset will be seen up close**

  The cost is 45–209 s per mesh instead of 24–37 s on a 3090, and more VRAM.
- **Generated assets ship under `GENERATED_OUTPUT_LICENCE`,** default
  `LicenseRef-Proprietary`.
  - The generators allow commercial use of their output: TRELLIS.2 and BiRefNet
    are MIT, and FLUX.2 [klein] 4B is Apache 2.0.
  - DINOv3's licence restricts uses (military, trade controls), not outputs.
  - The README credits "Built with DINOv3", as its licence asks wherever its
    materials are made available.
- **Setup is a pinned script for now** (`gpu/setup.sh`, about 20–25 minutes per
  rental). A Docker image built from it comes next, so a rental starts in
  minutes. Since 24 Oct that image exists (below).
- **Renting is explicit** (`gpu/rent.py up` and `down`):
  - The Hugging Face token is checked before any money is spent.
  - An instance that starts queued is destroyed at once, since it bills for disk
    while waiting for nothing.
  - `down` confirms nothing is left billing.

## The first real run (23 Oct, RTX 3090, $0.48 in all)

Two prompts no fixture covers, both from the New job form to DONE, every task
on its first attempt.

| | "a wooden rocking horse" | "a small potted fern" |
|---|---|---|
| Classifier (Haiku) | prop | foliage |
| Concepts (FLUX.2, 4 images) | 70 s | 70 s |
| Mesh (TRELLIS.2, 512) | 67 GPU-s, 29,874 triangles | 33 GPU-s, 29,146 triangles |
| After normalize | 19,399 triangles | 19,352 triangles |
| Contract | warnings only: C5 (7 open edges), C6 (8 pieces) | warnings only: C5 (190), C6 (36) |
| E5, texture used | 40% | 30% |
| F1 | passes, `LicenseRef-Proprietary` | passes |

- **Normalize now trims a third:** the provider asked TRELLIS.2 for 30,000
  triangles and got about that. The spike's tenfold cuts left thousands of
  pinholes; the rocking horse has 7 open edges.
- **The fern shows when to switch to 1024:** its fine leaflets merged into
  coarser fronds at 512.
- **FLUX.2 [klein]:** about 14 s per 1024 px image with CPU offload, 7.8 GB peak.
  The wrapped prompt gave a whole object on a plain background every time.

What the run fixed along the way (in `gpu/`):
- diffusers 0.40 and later need `huggingface_hub>=1.23`, which transformers 4.57
  cannot have. `diffusers==0.39.0` is the newest that fits, and it needs
  `accelerate` for the offload.
- **Offers go stale within minutes.** `rent.py` now creates with
  `--cancel-unavail`, so a taken offer creates nothing, and `up` accepts several
  offers to try in order. A host without the PyTorch image cached took over
  10 minutes to start, so the start wait is 30 minutes, with progress shown.
- **Some hosts' firewalls drop the direct SSH port.** `rent.py` falls back to
  vast.ai's SSH proxy, and the tunnel works through it.
- Scripts are uploaded with LF line endings whatever the checkout has: a CRLF
  `setup.sh` fails at `set -o pipefail`.
- NVIDIA's CMP mining cards are left out of the offers.
- Hugging Face answers its access check with an empty body: only the status counts.

## The prebuilt image (24 Oct, A10, $0.24 in all)

`apolloes/assetpipe-gpu` on Docker Hub, public: `gpu/setup.sh install` frozen into
an image for the A100, the 3090 and A-series, and the 4090, L4 and L40 (compute
8.0, 8.6, 8.9). No weights and no secrets; nvdiffrast's and nvdiffrec's licences
in `/licenses` (decision 0005). 24.5 GB, 3.7 GB of it on top of the PyTorch base.

One new prompt, "a ceramic teapot with a bamboo handle", from submit to DONE on
an A10 in the Netherlands ($0.28/h), every task on its first attempt:

| Step | Time |
|---|---|
| Create to running (image pulled, host had none of it) | 2 min 14 s |
| Weights (about 30 GB) | about 5 min, plus 1.5 lost to a reset connection |
| Models loaded and warmed up | 3 min 49 s |
| **Boot, create to ready** | **13 min (about 11 without the reset), against 12–25 from scratch** |
| Concepts (FLUX.2, 4 images) | 67 s |
| Mesh (TRELLIS.2, 512) | 65.6 GPU-s, 28,468 triangles |
| Normalize to catalog | 40 s, 19,382 triangles |

- **Labelled evaluation-only.** The server reported nvdiffrast and nvdiffrec, and
  the asset carries `LicenseRef-Evaluation-Only`; F1 passes with it.
- **Contract:** warnings only, C5 (86 open edges) and C6 (17 pieces), as on the
  3090. E5: 42% of the texture used.
- **The A10 kept pace with the 3090** at 512: 67 s of concepts and 66 GPU-s for
  the mesh, against 70 s and 67 GPU-s.
- **Boot is now mostly weights and model loading.** Shortening it further would
  mean keeping the weights on the host (a vast.ai volume) or in a private image.

What the image build taught (in `gpu/`):
- **8 compile jobs ran Docker's 16 GB VM out of memory**, which restarted mid-build.
  The image compiles with 4: about half an hour.
- **FlexGEMM asks for the GPU as it is imported**: its autotune configs are picked
  by the card's name and the platform, and its triton autotuners ask the driver
  for a benchmarker. The image's import check, which runs without a GPU, gives it
  stand-ins, and runs as its own layer, so a failing check costs seconds and not
  the half hour of compiling.
- **FlexGEMM and nvdiffrec were unpinned.** Both now name the commits the image
  was built from.
- **`docker push` re-uploads the 7 GB PyTorch base** at home upload speed, about
  two hours here. `rent.py build-image --push` first copies the base into the
  repository with `docker buildx imagetools create`, which Docker Hub does on its
  side in seconds. The push then uploaded only our 3.7 GB layer, in 18 minutes.
- **Hugging Face resets connections now and then.** The weights step retries,
  keeping what it already downloaded.
- Docker's disk needs about 40 GB for the build. On this machine it moved from C:
  to R:.
