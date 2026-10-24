# 0005: TRELLIS.2 output is evaluation-only while nvdiffrast is in the stack

Status: accepted, 24 Oct 2026. Amends 0004's licence decision.

## Context

0004 set generated assets to ship under `GENERATED_OUTPUT_LICENCE`, on the reading
that the generators allow commercial use of their output. That missed two
dependencies TRELLIS.2 installs:

- **nvdiffrast**, under the *Nvidia Source Code License (1-Way Commercial)*.
  Section 3.3 says the work "only may be used or intended for use
  non-commercially", meaning "for research or evaluation purposes only and not
  for any direct or indirect monetary gain".
- **nvdiffrec** (renderutils), under the NVIDIA Source Code License as well.

Generation itself needs neither. `Trellis2ImageTo3DPipeline.run()` uses only
CuMesh, FlexGEMM and PyTorch, all MIT or BSD. nvdiffrast's only job is in
`o_voxel.postprocess.to_glb`: it rasterizes the new mesh's UV layout into a
texel grid (`dr.rasterize`) and interpolates a 3D position for every texel
(`dr.interpolate`), so that the texture can be sampled from the voxels.
nvdiffrec serves only TRELLIS.2's video and PBR renderers, which we never call.

## Decision

- **Accept evaluation-only for now.** The GPU server reports the installed
  components whose licence forbids commercial use (`/health`, `noncommercial`).
  While it reports any, or while nothing is known, the `trellis2` provider
  declares `LicenseRef-Evaluation-Only` as the output licence.
  `GENERATED_OUTPUT_LICENCE` applies only once the stack is free of them. F1
  still passes, since a licence is recorded, and the catalog and job page show it.
- **The two assets of the first real run (23 Oct)** were recorded as
  `LicenseRef-Proprietary`. Asset rows are never changed after they are written,
  so they stay as they are. Both were evaluation output.
- The GPU Docker image may carry nvdiffrast and nvdiffrec: their licence allows
  redistribution under its own terms, with a full copy of it attached.

## The way out (a later step)

Replace the two nvdiffrast calls in `to_glb` with a pure-PyTorch UV rasterizer:
per triangle, the texels whose centres fall inside it, with their barycentric
weights. That is the same thing the contract's `_covered_texels`
(`src/assetpipe/contract/clauses/texturing.py`) does on the CPU. Check it texel
by texel against nvdiffrast on the spike meshes, drop both NVIDIA libraries
from the stack, and the provider's label follows by itself.
