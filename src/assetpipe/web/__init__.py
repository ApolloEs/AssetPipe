"""The web app: job submission (API and form), human gates, catalog, dashboard, and files from storage.

    flask --app assetpipe.web:create_app run

create_app takes its settings, engine and providers as arguments so tests can
pass their own; with none given it uses the configured ones. Request handlers
reach them through services().
"""

from __future__ import annotations

import atexit
import mimetypes
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta

from flask import Flask, current_app, redirect, send_from_directory, url_for
from sqlalchemy import Engine, text

from assetpipe.config import Settings, get_settings
from assetpipe.db.engine import get_engine
from assetpipe.providers import build_providers
from assetpipe.providers.base import Provider

# Windows' registry rarely knows .glb; without this it is served as a download.
mimetypes.add_type("model/gltf-binary", ".glb")


@dataclass(frozen=True)
class Services:
    settings: Settings
    engine: Engine
    providers: Mapping[str, Provider]


def services() -> Services:
    """The running app's settings, engine and providers."""
    return current_app.extensions["assetpipe"]


def create_app(
    settings: Settings | None = None,
    engine: Engine | None = None,
    providers: Mapping[str, Provider] | None = None,
    *,
    sweep: bool = True,
) -> Flask:
    settings = settings or get_settings()
    engine = engine or get_engine()
    providers = build_providers(settings) if providers is None else providers

    app = Flask(__name__)
    # Signs the session cookie that carries flash() messages; nothing else lives
    # in the session. SECRET_KEY keeps one key across gunicorn's processes: with
    # a key per process, the redirect after a button can land on the other one
    # and its message is lost.
    app.secret_key = settings.secret_key or secrets.token_hex(32)
    # Your own image: up to 20 MB, a third more as base64 in a JSON body
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
    app.extensions["assetpipe"] = Services(settings, engine, providers)

    # Imported here: the blueprints import services() from this module.
    from assetpipe.web import api, batches, catalog, dashboard, gates, gpu, jobs, studies
    from assetpipe.web.format import FILTERS

    app.register_blueprint(api.bp)
    app.register_blueprint(gpu.bp)
    app.register_blueprint(gates.bp)
    app.register_blueprint(catalog.bp)
    app.register_blueprint(dashboard.bp)
    app.register_blueprint(jobs.bp)
    app.register_blueprint(batches.bp)
    app.register_blueprint(studies.bp)
    app.jinja_env.filters.update(FILTERS)

    @app.context_processor
    def waiting_at_gates() -> dict[str, dict[str, int]]:
        """The nav shows how much is waiting for a person, on every page."""
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    """
                    SELECT (SELECT count(*) FROM jobs WHERE status = 'CONCEPT_REVIEW') AS concept,
                           (SELECT count(*) FROM jobs WHERE status = 'PLAN_REVIEW') AS plan,
                           (SELECT count(*) FROM part_jobs WHERE status = 'CONCEPT_REVIEW') AS parts,
                           (SELECT count(*) FROM part_jobs WHERE status = 'ASSET_REVIEW') AS asset,
                           (SELECT count(*) FROM jobs WHERE status = 'KIT_REVIEW') AS kit
                    """
                )
            ).one()
        return {"waiting": {"concept": row.concept, "plan": row.plan, "parts": row.parts, "asset": row.asset,
                            "kit": row.kit}}

    @app.get("/")
    def index():
        return redirect(url_for("dashboard.dashboard"))

    @app.get("/files/<path:stored>")
    def files(stored: str):
        """A file from storage, by the relative path the database stores.

        send_from_directory refuses any path that leads outside storage_dir
        (../.env, absolute paths) with a 404.
        """
        return send_from_directory(settings.storage_dir, stored)

    if sweep:
        # The web app sweeps too: reclamation must not depend on any one
        # worker being alive, and the dashboard should show requeued tasks.
        from assetpipe.queue.sweeper import start_sweeper
        from assetpipe.worker.worker import mark_owners_failed

        scheduler = start_sweeper(
            engine, timedelta(seconds=settings.sweep_seconds), on_dead=mark_owners_failed
        )
        atexit.register(scheduler.shutdown, wait=False)

    return app
