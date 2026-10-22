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

TRELLIS.2's raw GLBs are clean: winding-consistent, almost no degenerate
faces, no glTF errors. Our normalize breaks them. Decimating 200k to 20k
faces in Blender leaves 270–1107 non-manifold edges, inconsistent winding,
88–138 components and zero-length normals. Every asset was quarantined, and
three dense 1024 meshes could not be decimated under budget at all. The
fixtures never showed this, because they are low-poly models with added defects.

Next:
- The provider honours `MeshParams.target_triangles` through TRELLIS.2's own
  decimation (CuMesh), which kept the 200k meshes clean. Then normalize
  never has to cut tenfold.
- Normalize removes degenerate faces and recomputes normals after decimating.
- The UV unwrap of dense meshes slightly exceeds E2's overlap limit
  (0.27% against 0.1%). Revisit once meshes arrive near budget.

## Building the GPU image (lessons)

- Pin `transformers<5`. TRELLIS.2's setup leaves it unpinned, and version 5
  moved DINOv3's layers and loads BiRefNet in half precision.
- Do not fetch Eigen from gitlab.com at build time: three submodules do, and
  GitLab refused under load. Vendor or mirror it.
- Install o-voxel with `--no-deps`: it lists CuMesh as a git dependency and
  clones it a second time.
- Use the `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel` image: it has nvcc.
