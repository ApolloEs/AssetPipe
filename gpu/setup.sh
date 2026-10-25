#!/usr/bin/env bash
# Install TRELLIS.2 and FLUX.2 [klein], and download the weights.
#
#   bash setup.sh all        a fresh GPU host: install, check, weights (the default)
#   bash setup.sh install    install only; gpu/Dockerfile runs this, with no GPU,
#   bash setup.sh check      and then this, the import check, in a layer of its own
#   bash setup.sh weights    weights only; a host started from the image runs this
#
# gpu/rent.py runs it in tmux (log: /root/setup.log). For the image
# pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel (Python 3.11, nvcc). Every version
# is pinned; the lessons of the spike (decision 0002) are built in: transformers
# below 5, Eigen retried with a mirror fallback, o-voxel without deps, the MIT
# background remover.
#
# No nvdiffrast or nvdiffrec: their licence allows evaluation only. o-voxel's
# GLB export used nvdiffrast for its UV rasterization; uvraster.py, beside this
# script, takes its place by a one-line patch (decision 0006).
set -euo pipefail

TRELLIS_REPO=https://github.com/microsoft/TRELLIS.2.git
TRELLIS_COMMIT=75fbf01  # the spike's checkout
CUMESH_COMMIT=12289e1062f0603f2f0d0771b02e1395d247f26f  # what the spike built
FLEXGEMM_COMMIT=6dd94a859c26ee8246888502eada3dd8ad85532e  # what the first image built
TRANSFORMERS=transformers==4.57.6  # 5.x moved DINOv3's layers and loads BiRefNet in half precision
FLASH_ATTN=flash-attn==2.7.3  # a prebuilt wheel exists for torch 2.6 / cu12
# The newest diffusers with Flux2KleinPipeline that still works with transformers 4.x:
# from 0.40 it needs huggingface_hub>=1.23, and transformers 4.57 needs it below 1.0.
# Model CPU offload (FLUX.2 waits off the card) needs accelerate.
DIFFUSERS="diffusers==0.39.0 accelerate==1.15.0"
EIGEN_MIRROR=https://github.com/eigen-mirror/eigen.git

WORK=/root
EXT=/tmp/extensions
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)  # uvraster.py and its patch
export CUDA_HOME=/usr/local/cuda
PHASE=${1:-all}
# On a GPU host, compile only for its card. The image build has no GPU and sets
# the list itself (gpu/Dockerfile), as it may set MAX_JOBS for its memory.
if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ] && { [ "$PHASE" = all ] || [ "$PHASE" = install ]; }; then
  export TORCH_CUDA_ARCH_LIST=$(python -c "import torch; m, n = torch.cuda.get_device_capability(); print(f'{m}.{n}')")
fi
export MAX_JOBS=${MAX_JOBS:-$(( $(nproc) < 24 ? $(nproc) : 24 ))}
export PIP_ROOT_USER_ACTION=ignore

step() {
  local name=$1; shift
  local t0=$(date +%s)
  echo "=== $name: start $(date +%T)"
  "$@"
  echo "=== $name: done in $(( $(date +%s) - t0 ))s"
}

retry() {  # retry <tries> <command...>: for downloads from busy hosts
  local tries=$1; shift
  for i in $(seq 1 "$tries"); do
    "$@" && return 0
    echo "--- attempt $i of $tries failed: $*"
    sleep $(( i * 20 ))
  done
  return 1
}

clone_with_submodules() {  # url dir [commit]
  local url=$1 dir=$2 commit=${3:-}
  [ -d "$dir/.git" ] || retry 3 git clone -q "$url" "$dir"
  [ -n "$commit" ] && git -C "$dir" checkout -q "$commit"
  # Eigen comes from gitlab.com, which refused under load during the spike:
  # retry, then fall back to a GitHub mirror of the same history
  if ! retry 3 git -C "$dir" submodule update --init --recursive -q; then
    echo "--- gitlab.com failing: using the Eigen mirror $EIGEN_MIRROR"
    git config --global url."$EIGEN_MIRROR".insteadOf https://gitlab.com/libeigen/eigen.git
    git config --global --add url."$EIGEN_MIRROR".insteadOf https://gitlab.com/libeigen/eigen
    retry 3 git -C "$dir" submodule update --init --recursive -q
  fi
}

system_packages() {
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libjpeg-dev zlib1g-dev git >/dev/null
}

trellis_code() {
  clone_with_submodules "$TRELLIS_REPO" "$WORK/TRELLIS.2" "$TRELLIS_COMMIT"
}

python_packages() {
  # TRELLIS.2's --basic list, without gradio and tensorboard (the demo app and
  # training), and with transformers pinned
  pip install -q imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh \
    "$TRANSFORMERS" pandas lpips zstandard plyfile kornia timm huggingface_hub
  pip install -q git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
  pip install -q pillow-simd
}

cuda_extensions() {
  pip install -q "$FLASH_ATTN"
  mkdir -p "$EXT"
  clone_with_submodules https://github.com/JeffreyXiang/CuMesh.git "$EXT/CuMesh" "$CUMESH_COMMIT"
  pip install -q "$EXT/CuMesh" --no-build-isolation
  clone_with_submodules https://github.com/JeffreyXiang/FlexGEMM.git "$EXT/FlexGEMM" "$FLEXGEMM_COMMIT"
  pip install -q "$EXT/FlexGEMM" --no-build-isolation
  # o-voxel lists CuMesh as a git dependency; installing it would clone and
  # build CuMesh a second time (and hit gitlab.com again)
  rm -rf "$EXT/o-voxel" && cp -r "$WORK/TRELLIS.2/o-voxel" "$EXT/o-voxel"
  # Its GLB export rasterizes UVs with uvraster.py instead of nvdiffrast. The
  # patch fails, and stops setup, if the pinned source ever differs
  cp "$HERE/uvraster.py" "$EXT/o-voxel/o_voxel/uvraster.py"
  patch -d "$EXT/o-voxel" -p1 --forward --batch < "$HERE/o-voxel-uvraster.patch"
  pip install -q "$EXT/o-voxel" --no-build-isolation --no-deps
  # What actually got built, for pinning the Docker image exactly
  for repo in "$WORK/TRELLIS.2" "$EXT/CuMesh" "$EXT/FlexGEMM"; do
    echo "commit $(basename "$repo") $(git -C "$repo" rev-parse --short=12 HEAD)"
  done
}

flux() {
  pip install -q $DIFFUSERS
  # diffusers must not drag transformers to 5.x: pin it back, then prove both import
  pip install -q "$TRANSFORMERS"
}

check_imports() {
  cd "$WORK/TRELLIS.2"
  # Without a GPU (the image build) the extensions cannot find the driver's
  # libcuda.so.1; the CUDA toolkit's stub stands in for the import check only
  local stubs=""
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    stubs=$(mktemp -d)
    ln -s "$CUDA_HOME/lib64/stubs/libcuda.so" "$stubs/libcuda.so.1"
  fi
  NO_GPU=${stubs:+1} LD_LIBRARY_PATH="${stubs:+$stubs:}${LD_LIBRARY_PATH:-}" python - <<'EOF'
import os
if os.environ.get("NO_GPU"):
    # FlexGEMM asks for the GPU as it is imported: its kernels' autotune configs
    # are picked by the card's name and the platform, and its triton autotuners
    # ask the driver for a benchmarker. With no GPU, stand-ins answer: CUDA, no
    # card name (so its CUDA defaults), and a driver that cannot benchmark
    import torch
    from triton.runtime.driver import driver

    class NoGpu:
        def get_benchmarker(self):
            def refuse(*args, **kwargs):
                raise RuntimeError("no GPU: this is the import check")
            return refuse

    torch.cuda.is_available = lambda: True
    torch.cuda.get_device_name = lambda device=None: "no GPU"
    driver.set_active(NoGpu())
import importlib.metadata
import diffusers, flash_attn, cumesh, o_voxel, flex_gemm, torch, transformers
from diffusers import Flux2KleinPipeline
from o_voxel import postprocess, uvraster
from trellis2.pipelines import Trellis2ImageTo3DPipeline
assert transformers.__version__.startswith("4."), transformers.__version__
assert postprocess.dr is uvraster, "o-voxel's GLB export is not patched"
# The markers of server.py's NONCOMMERCIAL: none may be installed, or the
# output would be evaluation-only again
banned = [d.metadata["Name"] for d in importlib.metadata.distributions()
          if any(m in (d.metadata["Name"] or "").lower() for m in ("nvdiffrast", "nvdiffrec", "renderutils"))]
assert not banned, f"non-commercial components installed: {banned}"
print("IMPORTS OK", "torch", torch.__version__, "transformers", transformers.__version__,
      "diffusers", diffusers.__version__, "flash-attn", flash_attn.__version__)
EOF
}

weights() {
  python - <<'EOF'
import time

from huggingface_hub import snapshot_download
# TRELLIS.2 also needs one decoder from TRELLIS-image-large; its loader fetches
# just that file, where a snapshot here would download the whole older model
for repo in ("microsoft/TRELLIS.2-4B", "black-forest-labs/FLUX.2-klein-4B",
             "facebook/dinov3-vitl16-pretrain-lvd1689m", "ZhengPeng7/BiRefNet"):
    # Hugging Face resets a connection now and then; a retry keeps what was downloaded
    for attempt in range(1, 6):
        try:
            path = snapshot_download(repo)
            break
        except OSError as error:  # network and HTTP errors
            if attempt == 5:
                raise
            print(f"--- {repo}: {type(error).__name__}, retrying ({attempt} of 4)", flush=True)
            time.sleep(10 * attempt)
    print("weights", repo, path.rsplit("/", 1)[-1][:12], flush=True)
EOF
}

install_all() {
  step "system packages" system_packages
  step "TRELLIS.2 code" trellis_code
  step "python packages" python_packages
  step "CUDA extensions" cuda_extensions
  step "FLUX.2 (diffusers)" flux
}

t0=$(date +%s)
case "$PHASE" in
  all) install_all; step "import check" check_imports; step "weights" weights ;;
  install) install_all ;;
  check) step "import check" check_imports ;;
  weights) step "weights" weights ;;
  *) echo "usage: setup.sh [all|install|check|weights]" >&2; exit 2 ;;
esac
echo "=== SETUP_DONE ($PHASE) in $(( $(date +%s) - t0 ))s"
