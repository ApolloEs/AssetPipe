"""TRELLIS.2 spike: image -> GLB on a rented GPU, measured.

Runs on the GPU host, not in the pipeline (like blender/, it lives outside
src/ because it runs somewhere else). For each input image and each pipeline
setting it records the time for shape and texture, peak VRAM, the raw
triangle count and the GLB's size, and writes report.json beside the GLBs.

    python spike_trellis.py --images DIR --out DIR [--types 512 1024_cascade]

Background removal uses BiRefNet's MIT weights (ZhengPeng7/BiRefNet), not the
gated, non-commercial briaai/RMBG-2.0 that the published pipeline.json names
(finding F2). TRELLIS.2's own BiRefNet wrapper loads either; only the config
differs, so a copy of pipeline.json with that one name changed is enough.
Images that already have transparency skip background removal altogether.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from PIL import Image  # noqa: E402

MODEL = "microsoft/TRELLIS.2-4B"
MIT_REMBG = "ZhengPeng7/BiRefNet"
MIT_CONFIG = "pipeline_mit_rembg.json"

# Roughly what a generator hands the asset gate: dense, but not millions of
# triangles. Normalize decimates to the profile's budget (20k) later.
DECIMATION_TARGET = 200_000
TEXTURE_SIZE = 2048
# The README simplifies to nvdiffrast's limit (16.7M faces) before export. On a
# 24 GB card the 1024 setting can then run out of memory inside CuMesh, so the
# spike defaults lower: export decimates to 200k anyway.
PRE_EXPORT_FACES = 2_000_000


def model_dir() -> Path:
    """The weights, with a config whose background remover is BiRefNet (MIT)."""
    root = Path(snapshot_download(MODEL))
    config = json.loads((root / "pipeline.json").read_text())
    rembg = config["args"]["rembg_model"]
    rembg["args"]["model_name"] = MIT_REMBG
    (root / MIT_CONFIG).write_text(json.dumps(config, indent=2))
    return root


def timed(fn, *args, **kwargs):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    torch.cuda.synchronize()
    return result, time.perf_counter() - t0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--types", nargs="+", default=["512", "1024_cascade"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pre-export-faces", type=int, default=PRE_EXPORT_FACES)
    parser.add_argument("--only", nargs="*", default=None, help="image:type pairs to run")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    import o_voxel

    t0 = time.perf_counter()
    root = model_dir()
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(str(root), MIT_CONFIG)
    pipeline.cuda()
    load_seconds = time.perf_counter() - t0
    print(f"pipeline loaded in {load_seconds:.0f}s, rembg {MIT_REMBG}", flush=True)

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "model": MODEL,
        "rembg": MIT_REMBG,
        "load_seconds": round(load_seconds, 1),
        "decimation_target": DECIMATION_TARGET,
        "texture_size": TEXTURE_SIZE,
        "pre_export_faces": args.pre_export_faces,
        "runs": [],
    }
    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in {".png", ".webp", ".jpg", ".jpeg"})
    for image_path in images:
        image = Image.open(image_path)
        has_alpha = image.mode == "RGBA" and image.getextrema()[3][0] < 255
        for pipeline_type in args.types:
            if args.only and f"{image_path.stem}:{pipeline_type}" not in args.only:
                continue
            name = f"{image_path.stem[:24]}-{pipeline_type}"
            # A previous run's cached blocks would count against this one
            torch.cuda.empty_cache()
            run = {"image": image_path.name, "type": pipeline_type, "input_has_alpha": has_alpha}
            torch.cuda.reset_peak_memory_stats()
            try:
                meshes, generate_s = timed(
                    pipeline.run, image.copy(), seed=args.seed, pipeline_type=pipeline_type
                )
                mesh = meshes[0]
                mesh.simplify(args.pre_export_faces)
                glb, export_s = timed(
                    o_voxel.postprocess.to_glb,
                    vertices=mesh.vertices, faces=mesh.faces,
                    attr_volume=mesh.attrs, coords=mesh.coords,
                    attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
                    aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                    decimation_target=DECIMATION_TARGET, texture_size=TEXTURE_SIZE,
                    remesh=True, remesh_band=1, remesh_project=0, verbose=False,
                )
                path = args.out / f"{name}.glb"
                glb.export(str(path))  # plain PNG textures: the contract wants embedded, readable maps
                run.update(
                    ok=True,
                    generate_seconds=round(generate_s, 1),
                    export_seconds=round(export_s, 1),
                    peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    raw_faces=int(mesh.faces.shape[0]),
                    glb_faces=int(len(glb.faces)) if hasattr(glb, "faces") else None,
                    glb_bytes=path.stat().st_size,
                    glb=path.name,
                )
            except torch.cuda.OutOfMemoryError as exc:
                run.update(ok=False, error=f"out of memory: {exc}"[:300])
                torch.cuda.empty_cache()
            except Exception as exc:  # a spike records failures, it does not stop on them
                run.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:300])
            print(json.dumps(run), flush=True)
            report["runs"].append(run)
            (args.out / f"report{'-retry' if args.only else ''}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
