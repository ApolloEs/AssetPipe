"""Submit a study: every prompt once per variant, through the running web app.

    uv run python -m assetpipe.study submit studies/resolution.yaml
    uv run python -m assetpipe.study submit studies/resolution.yaml --provider fixture   (a free rehearsal)
    uv run python -m assetpipe.study submit studies/resolution.yaml --dry-run            (print, send nothing)

It goes through POST /assets like any client, so the API's own checks and
idempotency apply: submitting again creates nothing. A trellis2 study queues
work for the GPU, and the gpu-manager rents one as for any job.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from assetpipe.study import StudyError, key_prefix, load_study, submissions

DEFAULT_BASE_URL = "http://localhost:8000"
TIMEOUT_SECONDS = 30

# (url, body) -> (status, reply)
Post = Callable[[str, dict[str, Any]], tuple[int, dict[str, Any]]]


def post_json(url: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read())
        except ValueError:
            return exc.code, {"errors": [str(exc.reason)]}


OUTCOMES = {201: "submitted", 200: "already submitted", 409: "CONFLICT", 422: "REFUSED"}


def submit(path: Path, provider: str | None, base_url: str, dry_run: bool,
           post: Post = post_json, out=sys.stdout) -> int:
    """Submit every job of the study; returns the exit code (1 if any was refused)."""
    try:
        study = load_study(path)
        jobs = submissions(study, provider)
    except StudyError as exc:
        print(f"{path}: {exc}", file=out)
        return 1
    base_url = base_url.rstrip("/")
    provider = provider or study.provider
    print(f"{study.name}: {len(study.prompts)} prompts x {len(study.variants)} variants "
          f"= {len(jobs)} jobs on {provider}", file=out)

    failed = 0
    for key, body in jobs:
        label = f"  {key.row}. {body['prompt'][:48]:<48} {key.variant:<14}"
        if dry_run:
            print(f"{label} {json.dumps(body)}", file=out)
            continue
        try:
            status, reply = post(f"{base_url}/assets", body)
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            print(f"cannot reach the web app at {base_url}: {exc}", file=out)
            return 1
        outcome = OUTCOMES.get(status, f"HTTP {status}")
        detail = reply.get("id") if status in (200, 201) else "; ".join(reply.get("errors", []))
        print(f"{label} {outcome}: {detail}", file=out)
        failed += status not in (200, 201)

    if not dry_run:
        print(f"\nCompare at {base_url}/studies/{study.name}?provider={provider}", file=out)
        if failed:
            # A conflict: the file changed since its jobs were submitted, under the same keys
            print(f"{failed} not submitted. Keys start with {key_prefix(study.name, provider)!r}.", file=out)
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m assetpipe.study", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("submit", help="submit every prompt once per variant")
    sub.add_argument("file", type=Path)
    sub.add_argument("--provider", help="run on another provider than the file's (fixture: a free rehearsal)")
    sub.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"the web app (default {DEFAULT_BASE_URL})")
    sub.add_argument("--dry-run", action="store_true", help="print the jobs, send nothing")
    args = parser.parse_args(argv)
    return submit(args.file, args.provider, args.base_url, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
