"""Your own image as a job's concept (step 9, decision 0015).

A job may start from an uploaded PNG or JPEG instead of generated concepts:
the image becomes its only candidate at the concept gate, and the rest of the
pipeline runs as for any job. Two halves, so validation stays free of writes:

- prepare_image: check and clean the bytes (pure, no disk). PNG or JPEG only,
  told by content, not by name. The EXIF rotation is applied and every bit of
  metadata dropped (a phone photo carries its GPS position), alpha is kept, the
  longest side is brought down to MAX_SIDE (TRELLIS.2 reads ~518 px), and the
  result is a PNG: the GPU server takes nothing else.
- save: write it under storage/uploads/, named by the sha256 of the bytes as
  uploaded. Outside tasks/, so no attempt's cleanup can delete it; the same
  bytes always land on the same file, so a retried submit reuses it.

check_source validates what you declare about the image: where it came from,
its licence and, for a CC BY licence, the attribution. The licence is recorded
beside the generator's (jobs.source_image); F1 refuses an asset whose image's
licence is unknown (NOASSERTION).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from assetpipe.contract.clauses.provenance import (
    UNKNOWN_LICENCE,  # SPDX's NOASSERTION, which F1 refuses
)

MAX_BYTES = 20 * 1024 * 1024  # the GPU server's MAX_IMAGE_BYTES
MAX_PIXELS = 40_000_000  # larger is refused before decoding: a decompression bomb, or no photo anyone needs
MAX_SIDE = 2048
FORMATS = ("PNG", "JPEG")
UPLOADS_DIR = "uploads"

ORIGINS = ("own", "licensed", "unknown")
ORIGIN_LABELS = {
    "own": "my own work or photo",
    "licensed": "someone else's, under a licence",
    "unknown": "I don't know",
}
LICENCE_CHOICES = ("LicenseRef-Own-Work", "CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", UNKNOWN_LICENCE)
MAX_LICENCE = 100
MAX_ATTRIBUTION = 500
MAX_URL = 500
MAX_FILENAME = 200


class ImageError(ValueError):
    """An upload that cannot be a concept. The message is shown to the submitter."""


@dataclass(frozen=True)
class PreparedImage:
    png: bytes
    sha256: str  # of the bytes as uploaded
    width: int
    height: int

    @property
    def path(self) -> str:
        """Where save puts it, relative to storage."""
        return f"{UPLOADS_DIR}/{self.sha256[:2]}/{self.sha256}.png"


def decode_base64(data: Any) -> bytes:
    if not isinstance(data, str) or not data:
        raise ImageError("image.data is required: the image's bytes, base64-encoded")
    if data.startswith("data:"):  # a data URL as a browser makes one
        data = data.partition(",")[2]
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise ImageError("image.data is not valid base64") from None


def prepare_image(data: bytes) -> PreparedImage:
    if not data:
        raise ImageError("the image is empty")
    if len(data) > MAX_BYTES:
        raise ImageError(f"the image must be at most {MAX_BYTES // (1024 * 1024)} MB")
    try:
        image = Image.open(io.BytesIO(data))
    except Image.DecompressionBombError:
        raise ImageError("the image is too large to decode") from None
    except (UnidentifiedImageError, OSError):
        raise ImageError("the image must be a PNG or a JPEG") from None
    if image.format not in FORMATS:
        raise ImageError(f"the image must be a PNG or a JPEG, not {image.format}")
    if image.width * image.height > MAX_PIXELS:
        raise ImageError(f"the image is too large: {image.width}×{image.height} pixels")
    try:
        image.load()
        image = ImageOps.exif_transpose(image)
        has_alpha = "A" in image.getbands() or "transparency" in image.info
        image = image.convert("RGBA" if has_alpha else "RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        image.save(out, "PNG", optimize=False)  # a fresh image: no EXIF, no text chunks
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageError(f"the image could not be read: {exc}") from None
    return PreparedImage(out.getvalue(), hashlib.sha256(data).hexdigest(), image.width, image.height)


def save(prepared: PreparedImage, storage_dir: Path) -> str:
    """Write the image under storage (atomically, once) and return its relative path."""
    target = storage_dir / prepared.path
    if target.exists():
        return prepared.path
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(prepared.png)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return prepared.path


def needs_attribution(licence: str) -> bool:
    return licence.upper().startswith("CC-BY")


def check_source(body: Any) -> tuple[dict[str, Any], list[str]]:
    """What the submitter declares about the image -> (clean values, errors)."""
    if not isinstance(body, dict):
        return {}, ["image must be an object: data, origin, licence, and attribution or url if any"]
    errors: list[str] = []
    source: dict[str, Any] = {}

    origin = body.get("origin")
    if origin not in ORIGINS:
        errors.append(f"image.origin is required: one of {', '.join(ORIGINS)}")
    else:
        source["origin"] = origin

    licence = body.get("licence")
    if not isinstance(licence, str) or not licence.strip():
        errors.append(f"image.licence is required: an SPDX identifier, or {UNKNOWN_LICENCE} if unknown")
    elif len(licence) > MAX_LICENCE or any(c.isspace() for c in licence.strip()):
        errors.append("image.licence must be an SPDX identifier, without spaces")
    else:
        source["licence"] = licence.strip()

    attribution = body.get("attribution") or ""
    if not isinstance(attribution, str) or len(attribution) > MAX_ATTRIBUTION:
        errors.append(f"image.attribution must be text of at most {MAX_ATTRIBUTION} characters")
    elif "licence" in source and needs_attribution(source["licence"]) and not attribution.strip():
        errors.append(f"{source['licence']} requires attribution: say who made the image")
    else:
        source["attribution"] = attribution.strip() or None

    url = body.get("url") or ""
    if not isinstance(url, str) or len(url) > MAX_URL or (url and not url.startswith(("http://", "https://"))):
        errors.append("image.url must be an http(s) link")
    else:
        source["url"] = url.strip() or None

    filename = body.get("filename")
    # Only the name, never a path the client sent; shown on the job page
    source["filename"] = (Path(filename).name[:MAX_FILENAME] or None) if isinstance(filename, str) else None
    return source, errors


def upload_candidate(source_image: dict[str, Any], seed: int) -> dict[str, Any]:
    """The concept gate's candidate for an uploaded image. It carries the job's
    seed because Other views draws from each candidate's seed."""
    return {"path": source_image["path"], "seed": seed, "source": "upload"}
