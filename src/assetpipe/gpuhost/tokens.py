"""The checks before renting, so a bad token or a missing image never costs GPU time."""

from __future__ import annotations

import json
import ssl
import urllib.error
import urllib.request
from collections.abc import Callable

GATED_MODEL = "facebook/dinov3-vitl16-pretrain-lvd1689m"

Opener = Callable[..., object]


class CheckFailed(RuntimeError):
    """A check before renting failed; the message says what to fix."""


def _get(url: str, opener: Opener, headers: dict[str, str] | None = None) -> bytes:
    context = ssl.create_default_context()  # the system's certificates, like the browser
    request = urllib.request.Request(url, headers=headers or {})
    with opener(request, timeout=20, context=context) as response:
        return response.read()


def check_token(token: str, opener: Opener = urllib.request.urlopen) -> str:
    """The token's user name, if it is valid and can read the gated DINOv3 weights."""
    auth = {"Authorization": f"Bearer {token}"}
    try:
        user = json.loads(_get("https://huggingface.co/api/whoami-v2", opener, auth))["name"]
    except urllib.error.HTTPError as exc:
        raise CheckFailed(f"Hugging Face rejected HF_TOKEN ({exc.code}): check .env") from None
    except (urllib.error.URLError, OSError) as exc:
        raise CheckFailed(f"Hugging Face unreachable: {exc}") from None
    try:
        # Only the status counts: the body is not JSON
        _get(f"https://huggingface.co/api/models/{GATED_MODEL}/auth-check", opener, auth)
    except urllib.error.HTTPError as exc:
        raise CheckFailed(f"HF_TOKEN cannot read {GATED_MODEL} ({exc.code}): accept its licence on huggingface.co") from None
    return user


def image_exists(image: str, opener: Opener = urllib.request.urlopen) -> None:
    """GPU_IMAGE is on Docker Hub, so the host can pull it. Raises CheckFailed if not."""
    name, _, tag = image.rpartition(":") if ":" in image.split("/")[-1] else (image, "", "latest")
    namespace, _, repository = name.partition("/") if "/" in name else ("library", "", name)
    url = f"https://hub.docker.com/v2/namespaces/{namespace}/repositories/{repository}/tags/{tag}"
    try:
        _get(url, opener)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise CheckFailed(f"GPU_IMAGE {image} is not on Docker Hub: build and push it (rent.py build-image)") from None
        raise CheckFailed(f"Docker Hub answered {exc.code} for {image}") from None
    except (urllib.error.URLError, OSError) as exc:
        raise CheckFailed(f"Docker Hub unreachable: {exc}") from None
