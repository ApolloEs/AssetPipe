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
  minutes.
- **Renting is explicit** (`gpu/rent.py up` and `down`):
  - The Hugging Face token is checked before any money is spent.
  - An instance that starts queued is destroyed at once, since it bills for disk
    while waiting for nothing.
  - `down` confirms nothing is left billing.
