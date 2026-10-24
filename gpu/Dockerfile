# The GPU host's environment, finished: TRELLIS.2, its CUDA extensions, and
# FLUX.2 [klein]'s diffusers, so a rented machine only pulls this and downloads
# the weights (gpu/rent.py; decision 0004).
#
#   uv run python gpu/rent.py build-image --repo <dockerhub-user>/assetpipe-gpu
#
# Built without a GPU, so the architectures are named, not detected:
# 8.0 A100, 8.6 RTX 3090 and the A-series, 8.9 RTX 4090, L4 and L40.
#
# No model weights and no secrets. DINOv3's weights are gated and are not ours
# to redistribute; all of them download at boot (setup.sh weights).
#
# Contains nvdiffrast and nvdiffrec, under the NVIDIA Source Code License: for
# non-commercial research or evaluation only. Their licence texts are in
# /licenses, as their redistribution terms require (decision 0005).
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel

ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9"
# nvcc for three architectures takes 2-3 GB per job: 8 jobs ran a 16 GB Docker
# VM out of memory while compiling CuMesh, and restarted it
ARG MAX_JOBS=4
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    MAX_JOBS=${MAX_JOBS} \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONPATH=/root/TRELLIS.2

# Build context is gpu/ only (rent.py build-image): nothing else of the repo is sent
COPY setup.sh /opt/assetpipe/setup.sh
RUN bash /opt/assetpipe/setup.sh install \
 && mkdir -p /licenses \
 && for p in nvdiffrast nvdiffrec; do \
      f=$(ls /tmp/extensions/$p/LICENSE* | head -n 1) && cp "$f" "/licenses/$p-$(basename "$f")"; \
    done \
 && ls /licenses \
 && rm -rf /tmp/extensions /root/.cache/pip
# A layer of its own: a failing check reruns in seconds, not after the compile
RUN bash /opt/assetpipe/setup.sh check

LABEL org.opencontainers.image.title="assetpipe-gpu" \
      org.opencontainers.image.description="TRELLIS.2 and FLUX.2 [klein] inference environment for assetpipe (no weights)" \
      org.opencontainers.image.licenses="NOASSERTION; nvdiffrast and nvdiffrec: NVIDIA Source Code License (non-commercial), see /licenses"
