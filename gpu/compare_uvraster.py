"""gpu/uvraster.py against nvdiffrast, texel by texel, on real TRELLIS.2 meshes.

Runs on a GPU host started from an image that still has nvdiffrast (decision
0005's), with the server stopped, since both would not fit on the card:

    tmux kill-session -t gpu
    python /root/gpu/compare_uvraster.py --trellis /root/TRELLIS.2 --out /root/compare

For each prompt it makes one concept and one mesh, then exports that mesh with
o_voxel's to_glb three times: with nvdiffrast, with uvraster (both timed), and
with a recorder that runs both rasterizers on the same calls. The recorder
returns nvdiffrast's answers, so that export is the usual one, and compares:

- coverage: texels covered by one rasterizer only;
- positions: the interpolated 3D position of texels both cover;
- edges: how far each differing texel's centre lies from its triangle's edge;
- textures: both position maps baked as to_glb bakes them (BVH projection,
  voxel sampling, 8 bits, inpainting), and the PSNR of each map, over the
  texels a render samples and, apart, over the inpainted empty space.

One JSON line per mesh, then a summary with the pass bars (decision 0006),
in report.jsonl under --out.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import numpy as np
import nvdiffrast.torch as nvdiffrast
import o_voxel
import torch
import uvraster  # beside this file in /root/gpu, as server.py is
from server import Models

PROMPTS = (
    "a wooden barrel with iron bands",
    "a spindle-back wooden chair",
    "a ceramic teapot with a curved handle",
    "a potted fern",
    "a small leafy bush",
)
TARGETS = (30_000, 200_000)  # the mesh stage's target for a 20k budget, and the server's default
POSITION_TOLERANCE = 1e-4  # in the unit cube; a 512 grid's voxel is 0.002
BARS = {"identical_share": 0.999, "within_one_texel_share": 1.0, "psnr_db": 40.0, "to_glb_slowdown": 1.10}
MAPS = (("base_color", 3), ("metallic", 1), ("roughness", 1), ("alpha", 1))  # inpaint radius, as to_glb


class Recorder:
    """Stands in for o_voxel.postprocess's `dr`: both rasterizers, nvdiffrast's answers."""

    def __init__(self) -> None:
        self.report: dict = {}

    def RasterizeCudaContext(self, device=None):
        # to_glb makes one context per export: a fresh merged raster of our own
        self.mine, self.offset, self.uv = None, 0, None
        self.seconds = {"nvdiffrast": 0.0, "uvraster": 0.0}
        return nvdiffrast.RasterizeCudaContext(device=device)

    def rasterize(self, ctx, pos, tri, resolution):
        theirs = self._timed("nvdiffrast", nvdiffrast.rasterize, ctx, pos, tri, resolution=resolution)
        mine, _ = self._timed("uvraster", uvraster.rasterize, None, pos, tri, resolution=resolution)
        # Merged as to_glb merges nvdiffrast's chunks: ids offset, later chunks on top
        covered = mine[..., 3:4] > 0
        mine[..., 3:4] += self.offset
        self.mine = mine if self.mine is None else torch.where(covered, mine, self.mine)
        self.offset += tri.shape[0]
        self.uv = pos[0, :, :2]
        return theirs

    def interpolate(self, attr, rast, tri):
        theirs = nvdiffrast.interpolate(attr, rast, tri)
        mine, _ = uvraster.interpolate(attr, self.mine, tri)
        bake_inputs = sys._getframe(1).f_locals  # to_glb's own: its BVH, volume and layout
        self.report = self._compare(rast, self.mine, theirs[0][0], mine[0], tri, bake_inputs)
        return theirs

    def _compare(self, rast_a, rast_b, pos_a, pos_b, tri, f) -> dict:
        size = rast_a.shape[1]
        cover_a, cover_b = rast_a[0, ..., 3] > 0, rast_b[0, ..., 3] > 0
        both = cover_a & cover_b
        error = (pos_a - pos_b).norm(dim=-1)
        moved = both & (error > POSITION_TOLERANCE)
        differs = (cover_a ^ cover_b) | moved
        union = int((cover_a | cover_b).sum())
        # Each differing texel's distance to the nearest edge of the triangle covering it
        face = torch.where(cover_b, rast_b[0, ..., 3], rast_a[0, ..., 3]).long() - 1
        rows, cols = differs.nonzero().unbind(1)
        texel_uv = (self.uv + 1) * 0.5 * size
        distance = _edge_distance(texel_uv[tri.long()[face[rows, cols]]],
                                  torch.stack([cols, rows], 1).float() + 0.5)
        maps_a, maps_b = _bake(pos_a, cover_a, f), _bake(pos_b, cover_b, f)
        # What a render samples: covered texels and their neighbours (bilinear
        # filtering). The rest is inpainting into empty texture space
        sampled = torch.nn.functional.max_pool2d((cover_a | cover_b).float()[None, None], 3, 1, 1)[0, 0] > 0
        sampled = sampled.cpu().numpy()
        return {
            "texels": {
                "covered": union,
                "only_nvdiffrast": int((cover_a & ~cover_b).sum()),
                "only_uvraster": int((cover_b & ~cover_a).sum()),
                "position_differs": int(moved.sum()),
                "identical_share": round(1 - int(differs.sum()) / max(union, 1), 6),
                "face_id_agrees_share": round(
                    float((rast_a[0, ..., 3] == rast_b[0, ..., 3])[both].float().mean()) if both.any() else 1.0, 6),
            },
            "edge_distance_max": round(float(distance.max()), 4) if distance.numel() else 0.0,
            "within_one_texel_share": round(float((distance <= 1.0).float().mean()), 6) if distance.numel() else 1.0,
            "position_error": {"max": float(error[both].max()) if both.any() else 0.0,
                               "mean": float(error[both].mean()) if both.any() else 0.0},
            "psnr_db": {
                "sampled": {name: _psnr(maps_a[name][sampled], maps_b[name][sampled]) for name, _ in MAPS},
                "empty": {name: _psnr(maps_a[name][~sampled], maps_b[name][~sampled]) for name, _ in MAPS},
            },
            "raster_seconds": {k: round(v, 4) for k, v in self.seconds.items()},
        }

    def _timed(self, name, call, *args, **kwargs):
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = call(*args, **kwargs)
        torch.cuda.synchronize()
        self.seconds[name] += time.perf_counter() - started
        return result


def _bake(pos: torch.Tensor, mask: torch.Tensor, f) -> dict[str, np.ndarray]:
    """The texture maps from a position map, as to_glb makes them (TRELLIS.2 75fbf01)."""
    from flex_gemm.ops.grid_sample import grid_sample_3d

    valid = pos[mask]
    _, face_id, uvw = f["bvh"].unsigned_distance(valid, return_uvw=True)
    valid = (f["vertices"][f["faces"][face_id.long()]] * uvw.unsqueeze(-1)).sum(dim=1)
    volume = f["attr_volume"]
    attrs = torch.zeros(*mask.shape, volume.shape[1], device=pos.device)
    attrs[mask] = grid_sample_3d(
        volume,
        torch.cat([torch.zeros_like(f["coords"][:, :1]), f["coords"]], dim=-1),
        shape=torch.Size([1, volume.shape[1], *f["grid_size"].tolist()]),
        grid=((valid - f["aabb"][0]) / f["voxel_size"]).reshape(1, -1, 3),
        mode="trilinear",
    )
    holes = (~mask).cpu().numpy().astype(np.uint8)
    maps = {}
    for name, radius in MAPS:
        channel = np.clip(attrs[..., f["attr_layout"][name]].cpu().numpy() * 255, 0, 255).astype(np.uint8)
        maps[name] = cv2.inpaint(channel, holes, radius, cv2.INPAINT_TELEA)
    return maps


def _edge_distance(corners: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Per point, the distance to the nearest of its triangle's three edges."""
    best = torch.full((points.shape[0],), math.inf, device=points.device)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = corners[:, i], corners[:, j]
        t = ((points - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1).clamp(min=1e-12)
        nearest = a + t.clamp(0, 1)[:, None] * (b - a)
        best = torch.minimum(best, (points - nearest).norm(dim=-1))
    return best


def _psnr(a: np.ndarray, b: np.ndarray) -> float | None:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return None if mse == 0 else round(10 * math.log10(255**2 / mse), 2)  # None: identical


def export(models: Models, mesh, target: int, workdir: Path, dr) -> tuple[bytes, float]:
    o_voxel.postprocess.dr = dr
    torch.cuda.synchronize()
    started = time.perf_counter()
    glb = models.export(mesh, target, workdir)
    torch.cuda.synchronize()
    return glb, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trellis", type=Path, required=True, help="the TRELLIS.2 checkout")
    parser.add_argument("--out", type=Path, default=Path("/root/compare"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pipeline-type", default="512")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = args.out / "report.jsonl"
    report.write_text("")

    models = Models(args.trellis)
    recorder = Recorder()
    rows = []
    for n, prompt in enumerate(PROMPTS):
        png = base64.b64decode(models.concepts(prompt, 1, args.seed)[0]["png"])
        (args.out / f"{n}-concept.png").write_bytes(png)
        mesh, _ = models.generate(png, args.seed, args.pipeline_type)
        if n == 0:  # the first export compiles kernels: not timed
            export(models, mesh, TARGETS[0], args.out, nvdiffrast)
            export(models, mesh, TARGETS[0], args.out, uvraster)
        for target in TARGETS:
            glb, seconds_a = export(models, mesh, target, args.out, nvdiffrast)
            (args.out / f"{n}-{target}-nvdiffrast.glb").write_bytes(glb)
            glb, seconds_b = export(models, mesh, target, args.out, uvraster)
            (args.out / f"{n}-{target}-uvraster.glb").write_bytes(glb)
            export(models, mesh, target, args.out, recorder)
            row = {"prompt": prompt, "seed": args.seed, "target": target, **recorder.report,
                   "to_glb_seconds": {"nvdiffrast": round(seconds_a, 2), "uvraster": round(seconds_b, 2)}}
            rows.append(row)
            with report.open("a") as out:
                out.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        del mesh
        torch.cuda.empty_cache()
    o_voxel.postprocess.dr = nvdiffrast

    psnrs = [v for row in rows for v in row["psnr_db"]["sampled"].values()]
    measured = {
        "identical_share": min(row["texels"]["identical_share"] for row in rows),
        "within_one_texel_share": min(row["within_one_texel_share"] for row in rows),
        "psnr_db": min((v for v in psnrs if v is not None), default=math.inf),
        "to_glb_slowdown": round(sum(r["to_glb_seconds"]["uvraster"] for r in rows)
                                 / sum(r["to_glb_seconds"]["nvdiffrast"] for r in rows), 3),
    }
    passed = {k: (measured[k] <= bar if k == "to_glb_slowdown" else measured[k] >= bar) for k, bar in BARS.items()}
    summary = {"summary": True, "measured": measured, "bars": BARS, "passed": passed, "all_passed": all(passed.values())}
    with report.open("a") as out:
        out.write(json.dumps(summary) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
