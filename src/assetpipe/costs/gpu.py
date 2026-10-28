"""GPU time as a cost event: seconds, the session they ran on, and its dollars.

A GPU provider's work runs on the gpu-manager's open session, so that session's
$/h prices it: cost_usd = seconds x dph / 3600, written in the stage's apply.
With no open session (a rental the manager never adopted) the session is
unknown and cost_usd stays NULL: unpriced, not free. A provider that runs here
(the fixture) costs nothing, so its events are written at $0.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import Connection, text

from assetpipe.gpuhost.policy import OPEN
from assetpipe.providers import GPU_PROVIDERS


def record_gpu_seconds(
    conn: Connection, *, job_id: UUID, task_id: UUID, provider: str, seconds: float,
    part_job_id: UUID | None = None,
) -> None:
    """Recorded even at 0 seconds: "measured, and free" differs from "never measured"."""
    conn.execute(
        text(
            """
            INSERT INTO cost_events (job_id, part_job_id, task_id, provider, kind, quantity,
                                     gpu_session_id, cost_usd, detail)
            SELECT :job_id, :part_job_id, :task_id, :provider, 'gpu_seconds', CAST(:seconds AS numeric),
                   s.id,
                   CASE WHEN NOT :on_gpu THEN 0 ELSE CAST(:seconds AS numeric) * s.dph / 3600 END,
                   CASE WHEN s.id IS NULL THEN NULL ELSE jsonb_build_object('dph', s.dph) END
            FROM (SELECT 1) AS one
            LEFT JOIN gpu_sessions s ON :on_gpu AND s.state = ANY(:open)
                                    AND s.contract_at IS NOT NULL AND s.dph IS NOT NULL
            """
        ),
        {"job_id": job_id, "part_job_id": part_job_id, "task_id": task_id, "provider": provider,
         "seconds": seconds, "on_gpu": provider in GPU_PROVIDERS, "open": list(OPEN)},
    )
