# One image for the web app and the workers, with the exact tools the pipeline
# was developed against. Every download is pinned by version AND checksum, so
# an upstream change fails the build instead of silently changing the output.
#
# The internet is needed only to build this image. Running it is offline.

# --- tools: download and verify, nothing of this stage ships but the binaries ---
FROM debian:trixie-slim AS tools

ARG BLENDER_VERSION=5.2.2
ARG BLENDER_SHA256=84098912789dc450e95697c4184fb8a90acbe5111c2ba4aede3fecb57806a168
ARG GLTFPACK_VERSION=1.3
ARG GLTFPACK_SHA256=0666d9dc40d60fe5b9a45f3fc24f8e6ca87112974bd5de9ca57152aa13d06017
ARG GLTF_VALIDATOR_VERSION=2.0.0-dev.3.10
# Khronos publishes no checksum for this release; pinned from the first
# download (trust on first use), so a later swap of the file still fails here.
ARG GLTF_VALIDATOR_SHA256=168eba887964125abe17ae97899b38d0b3cfd73c266c78424c194929ddcbc522

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl unzip xz-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /downloads

RUN curl -fsSL -o blender.tar.xz \
        "https://download.blender.org/release/Blender${BLENDER_VERSION%.*}/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
    && echo "${BLENDER_SHA256}  blender.tar.xz" | sha256sum -c - \
    && mkdir /opt/blender \
    && tar -xJf blender.tar.xz -C /opt/blender --strip-components=1 \
    && rm blender.tar.xz

RUN curl -fsSL -o gltfpack.zip \
        "https://github.com/zeux/meshoptimizer/releases/download/v${GLTFPACK_VERSION}/gltfpack-ubuntu.zip" \
    && echo "${GLTFPACK_SHA256}  gltfpack.zip" | sha256sum -c - \
    && unzip -q gltfpack.zip -d gltfpack \
    && install -m 0755 gltfpack/gltfpack /usr/local/bin/gltfpack

RUN curl -fsSL -o validator.tar.xz \
        "https://github.com/KhronosGroup/glTF-Validator/releases/download/${GLTF_VALIDATOR_VERSION}/gltf_validator-${GLTF_VALIDATOR_VERSION}-linux64.tar.xz" \
    && echo "${GLTF_VALIDATOR_SHA256}  validator.tar.xz" | sha256sum -c - \
    && mkdir validator && tar -xJf validator.tar.xz -C validator \
    && install -m 0755 "$(find validator -type f -name gltf_validator | head -n 1)" /usr/local/bin/gltf_validator


# --- app: the pipeline itself ---
FROM python:3.12-slim AS app

# Libraries headless Blender links against. No display is used: Cycles renders
# on the CPU (addendum 5), but the binary still loads these at startup.
# openssh-client: the gpu-manager reaches the rented GPU over SSH (decision 0007).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxext6 libxkbcommon0 \
        libsm6 libice6 libgl1 libegl1 libglib2.0-0 \
        openssh-client \
    && rm -rf /var/lib/apt/lists/*

COPY --from=tools /opt/blender /opt/blender
COPY --from=tools /usr/local/bin/gltfpack /usr/local/bin/gltf_validator /usr/local/bin/
COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH=/app/.venv/bin:$PATH \
    BLENDER_BIN=/opt/blender/blender \
    GLTFPACK_BIN=/usr/local/bin/gltfpack \
    GLTF_VALIDATOR_BIN=/usr/local/bin/gltf_validator \
    STORAGE_DIR=/data/storage

WORKDIR /app

# Dependencies first, so editing the code does not reinstall them.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md alembic.ini ./
COPY src ./src
COPY blender ./blender
COPY profiles ./profiles
COPY models.yaml ./
COPY prompts ./prompts
COPY migrations ./migrations
COPY fixtures ./fixtures
# Installed editable (uv's default): config.PROJECT_ROOT is found from the
# package's own path, and must point at /app, where profiles/ and blender/ live.
RUN uv sync --frozen --no-dev

# generated/ is gitignored and deterministic: the image makes its own.
RUN python fixtures/dirty.py

# Not root. /data/storage is created here so a fresh named volume inherits
# this user as its owner.
RUN useradd --create-home --uid 10001 assetpipe \
    && mkdir -p /data/storage \
    && chown -R assetpipe:assetpipe /data/storage
USER assetpipe

# Exec form: python is PID 1 and receives SIGTERM itself, which the worker's
# graceful stop relies on. Compose overrides this for the web app.
CMD ["python", "-m", "assetpipe.worker"]
