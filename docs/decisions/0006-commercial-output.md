# 0006: Commercial output, with nvdiffrast replaced by a PyTorch rasterizer

Status: accepted, 25 Oct 2026. Supersedes 0005 for assets made from now on.

## Context

0005 labelled TRELLIS.2 output `LicenseRef-Evaluation-Only`, because o-voxel's
GLB export (`o_voxel.postprocess.to_glb`) rasterizes the new mesh's UV layout with
nvdiffrast, licensed for research and evaluation only. It makes two calls:
`dr.rasterize` draws the layout into the texel grid (in 100k-face chunks, the face
id in the alpha channel), and `dr.interpolate` gives each covered texel a 3D
position. After that only the coverage mask and the positions are used: the BVH
projection finds its own faces. TRELLIS.2's renderers and its texturing pipeline
also import nvdiffrast, and nvdiffrec, but only when used; the server never uses
them. utils3d's rasterization module likewise.

## Decision

- **`gpu/uvraster.py` replaces nvdiffrast in the export.** Plain PyTorch, about
  150 lines, answering the same two calls with nvdiffrast's conventions, so the
  patch to o-voxel (`gpu/o-voxel-uvraster.patch`) is its one import line. It
  follows nvdiffrast's CUDA rasterizer (cudaraster) where that decides a texel:
  - vertices snap to 1/16 texel (cudaraster's `CR_SUBPIXEL_LOG2 = 4`), rounded
    to nearest, ties to even;
  - coverage is tested exactly, in integer subpixels, at texel centres;
  - a centre exactly on an edge belongs to one side only: not to an edge that,
    walked counter-clockwise, goes up or goes left level;
  - the weights (`rast[..., 0:2]`, those of vertices 0 and 1) come from the
    unsnapped vertices.
  Triangles are tested in their bounding boxes, packed into chunks of at most
  2^22 candidate texels.
- **The image installs neither nvdiffrast nor nvdiffrec.** `setup.sh` patches
  o-voxel before installing it. Its import check fails the build if the export is
  not patched, or if a package matching the server's `NONCOMMERCIAL` markers is
  installed. The server keeps reporting them (`/health`, `noncommercial`), so an
  image that carried them again would be labelled evaluation-only again.
- **New `trellis2` assets carry `GENERATED_OUTPUT_LICENCE`** (default
  `LicenseRef-Proprietary`). The provider needed no change: this is 0005's switch.
- **Assets made before keep `LicenseRef-Evaluation-Only`.** Asset rows are never
  changed after they are written, and they were made with nvdiffrast.

## The check, texel by texel

`gpu/compare_uvraster.py` on a rented RTX A5000, from the old image, which still
had nvdiffrast: 5 prompts (a barrel, a spindle chair, a teapot, a fern, a bush),
each mesh exported at 30k and at 200k triangles, 2048² textures. Inside `to_glb`
a recorder ran both rasterizers on the same calls and baked both position maps as
`to_glb` bakes them. The texture PSNR counts the texels a render samples (covered,
and their neighbours); the inpainted empty space is reported apart.

| Bar | Set | Measured (worst of 10) |
|---|---|---|
| Texels identical (coverage, and position within 1e-4) | ≥ 99.9% | 99.92% |
| Differing texels within 1 texel of an edge | all | all; at most 0.042 texel |
| Texture PSNR, sampled texels | ≥ 40 dB | 53.8 dB (metallic); base colour ≥ 64.9 |
| `to_glb` time, uvraster against nvdiffrast | ≤ 1.10× | 1.012× in total |

Coverage and face ids were identical on every mesh. What differs is the
interpolated position of up to 0.08% of texels, all on triangle edges, by at most
0.0022 in the unit cube: float rounding of the weights at an edge. The rasterizer
itself takes 26–37 ms per export against nvdiffrast's 2–6 ms, out of 10–20 s.

It took three runs, on one rental ($0.45):
1. Exact texel centres, no snapping: 99.22% identical at worst, sampled-texture
   PSNR down to 29.5 dB. nvdiffrast snaps vertices, so texels near an edge went
   the other way.
2. With the snap, but every centre on an edge counted inside: nvdiffrast never
   covered a texel uvraster missed, but uvraster covered up to 0.2% more. With
   vertices on a 1/16 grid, centres land exactly on edges often; and the weights
   from snapped vertices moved positions by 3e-5 on average.
3. With cudaraster's tie rule and unsnapped weights, settled first on synthetic
   triangles against nvdiffrast on the same host: all bars met.

The interim measure of the PSNR, over the whole texture, was dominated by
`cv2.inpaint` filling empty texture space from the island borders: a handful of
border texels that differ change the fill far into the gaps. That space is never
sampled by a render, so the bar counts the sampled texels.

## The real job (25 Oct, L4, $0.46)

`apolloes/assetpipe-gpu:2316cd7dd051`, built from these changes, on an NVIDIA L4 in
Czechia ($0.39/h). Its build's import check passed with neither NVIDIA library
installed, and the server's warm-up export, through uvraster, ran at boot.

- **`/health` listed no non-commercial component** (`"noncommercial": []`), for
  the first time.
- **"a wooden barrel with iron bands"** (prop, 0.9 m) went from submit to DONE
  through both gates. The asset carries `LicenseRef-Proprietary`, and F1 passes
  with it.
- **Contract:** every hard clause passes. Warnings: C5 (3,093 open edges) and C6
  (495 pieces), both from TRELLIS.2's mesh, more than the teapot's 86 and 17; E5,
  43% of the texture used. 29,327 triangles from TRELLIS.2, 18,893 after
  normalize.
- **Cost:** $0.46, more than the $0.30 estimated. The host's SSH dropped
  connections now and then, so `wait` never saw the server ready, though it was
  ready after 291 s, and the instance sat idle for about 40 minutes until that
  was noticed. Also, `up` gave up on SSH after a minute twice today, while the
  host still unpacked the image, and left the instance off the record. It now
  records the instance first, so `down` can always destroy it, and waits up to
  five minutes.
