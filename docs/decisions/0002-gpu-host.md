# 0002: Mesh generation runs on a rented vast.ai GPU

Status: accepted, 22 Oct 2026, after a measured spike. Settles F2.

## Context

Phase 2 replaces the fixture provider with TRELLIS.2-4B (image to textured
mesh, MIT). It needs an NVIDIA GPU with at least 24 GB, Linux and CUDA 12.4.
The development machine has an RTX 2080 with 8 GB, so the GPU is rented.

## Decision

- **Host: vast.ai, on demand, a 24 GB Ampere or Ada card** (RTX 3090 or 4090),
  verified host, reliability ≥ 0.98. On demand, because the first build
  compiles CUDA extensions for about 16 minutes and an interruptible host can
  take the machine back halfway through.
- **Not the RTX 5090 for now.** TRELLIS.2 pins PyTorch 2.6 with CUDA 12.4 and
  compiles its own extensions (flash-attn, nvdiffrast, CuMesh, o-voxel,
  FlexGEMM). Blackwell (sm_120) needs PyTorch 2.7+ with CUDA 12.8, and there
  are no proven sm_120 builds of those extensions. If 24 GB runs out, the step
  up is a 48 GB RTX A6000 or L40S, which run the same stack.
- **F2: background removal uses BiRefNet's MIT weights** (`ZhengPeng7/BiRefNet`),
  not the gated, non-commercial `briaai/RMBG-2.0` that TRELLIS.2's
  `pipeline.json` names. Its own BiRefNet wrapper loads either; only the
  config changes. Verified on an image with no transparency.
- **The GPU host sees one secret:** a fine-grained, read-only Hugging Face
  token for gated models (DINOv3). Never the database or the Anthropic key.

## The spike (`gpu/spike_trellis.py`, RTX 3090, $0.28/h)

Seven images (three props, three foliage, one prop on a white background),
each at the 512 and 1024 cascade settings.

| | 512 | 1024 cascade |
|---|---|---|
| Generation | 24–37 s | 45–209 s |
| Export to GLB (200k faces, 2048 px) | 17–24 s | 26–45 s |
| Peak VRAM (PyTorch's share only) | 2.6–4.2 GB | 2.9–15.4 GB |
| GPU cost per asset | about $0.004 | about $0.01–0.02 |

- All 14 generations succeed on 24 GB, provided the mesh is simplified to
  2M faces before export. At the README's 16.7M, CuMesh ran out of memory
  on the two densest meshes.
- Loading the pipeline takes about 2.7 minutes per machine start.
- The output is +Y up (glTF's convention), scaled to a unit box.
- The whole spike, including setup and one abandoned instance: $0.40.

## What the spike found in our own pipeline

*Corrected 23 Oct, after measuring every step of normalize: the first reading
above blamed decimation and called the raw meshes clean. They are valid glTF,
but not clean topology.*

All 14 spike meshes were quarantined by our normalize at first. The causes, measured:

- **Thin parts are two back-to-back surfaces.** TRELLIS.2 models paper,
  canvas and leaves as two coincident surfaces facing opposite ways (508 such
  triangle pairs on the typewriter). Blender's weld kept one side of each,
  leaving a flap on an edge shared with the body: three faces on one edge (C1)
  and the inconsistent winding (C4). Normalize now finds the pairs before the
  weld and gives each sheet a hairline thickness (0.1% of the asset's size).
- **Surfaces touch along single edges.** Normalize splits every edge still
  shared by three or more faces and nudges the copies apart, so that no weld,
  ours or the contract's, joins them again. Its final merge is never finer
  than the contract's 1 µm weld.
- **Decimation folds triangles.** A tenfold collapse tucks triangles back under
  their neighbours. The folds blocked further collapses (the "stalled at 26k"
  meshes), overlapped in UV space (E2) and split the UVs into thousands of
  islands. They are removed after each pass; at most a pinhole remains, which
  C5 reports as a warning.
- **Zero tangents, not normals,** failed the format clause: a handful of
  sliver corners got no MikkTSpace tangent. They are replaced after export
  with a unit tangent perpendicular to the normal.
- **The textures were nearly empty:** UV islands covered 0.3% of the texture,
  because Smart UV Project's margin is paid per island. Gaps are now in pixels,
  and islands are cut at 45° rather than 66°; coverage is about 30%. The
  contract gained E5 to catch this (decision 0003).

Result: all 14 spike meshes pass the contract, with only C5 (pinholes) and C6
(separate pieces) as warnings.

Still worth doing upstream: the provider honours `MeshParams.target_triangles`
through TRELLIS.2's own decimation, so normalize trims a third instead of 90%.

## Building the GPU image (lessons)

- Pin `transformers<5`. TRELLIS.2's setup leaves it unpinned, and version 5
  moved DINOv3's layers and loads BiRefNet in half precision.
- Do not fetch Eigen from gitlab.com at build time: three submodules do, and
  GitLab refused under load. Vendor or mirror it.
- Install o-voxel with `--no-deps`: it lists CuMesh as a git dependency and
  clones it a second time.
- Use the `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel` image: it has nvcc.
