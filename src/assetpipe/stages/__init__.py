"""Pipeline stages. Each module builds one Stage: (StageContext) -> Outcome."""

from __future__ import annotations

from collections.abc import Mapping

from assetpipe.classifier.base import Classifier
from assetpipe.judge.core import Judge
from assetpipe.kits.planner import KitPlanner
from assetpipe.providers.base import Provider
from assetpipe.worker.stage import Stage


def provider_for(providers: Mapping[str, Provider], name: str) -> Provider:
    """The provider a job names. Unknown names fail the attempt with a clear message."""
    provider = providers.get(name)
    if provider is None:
        raise LookupError(f"no provider named {name!r}")
    return provider

def build_stages(
    providers: Mapping[str, Provider], classifier: Classifier, judges: Mapping[str, Judge | None] | None = None,
    planner: KitPlanner | None = None,
) -> dict[str, Stage]:
    """Every stage this codebase can run, keyed by tasks.stage

    A worker claims only these, so a task for a stage not written yet awaits in the queue instead of failing.
    judges: the concept_judge and asset_judge roles, None where the model has no key.
    planner: the kit_planner role, None where its model has no key.
    """
    # each stage module imports provider_for from this module
    from assetpipe.judge.stage import make_judge_stage
    from assetpipe.stages.catalog import make_catalog_stage
    from assetpipe.stages.classify import make_classify_stage
    from assetpipe.stages.concept import make_concept_stage
    from assetpipe.stages.kit_assemble import kit_assemble
    from assetpipe.stages.kit_plan import make_kit_plan_stage
    from assetpipe.stages.mesh import make_mesh_stage
    from assetpipe.stages.normalize import normalize
    from assetpipe.stages.optimize import optimize
    from assetpipe.stages.preview import preview
    from assetpipe.stages.validate import make_validate_stage
    from assetpipe.stages.views import make_views_stage

    return {
        "concept": make_concept_stage(providers),
        "classify": make_classify_stage(classifier),  # text only, beside concept
        "views": make_views_stage(providers),  # other views of a candidate, at the concept gate
        "mesh": make_mesh_stage(providers),
        "preview": preview,  # four views of the raw mesh, for the asset gate and its judge
        "judge": make_judge_stage(judges or {}, providers),  # both gates, for jobs not in manual mode
        "kit_plan": make_kit_plan_stage(planner),  # a confirmed kit's draft parts, for the plan gate
        "normalize": normalize,  # no provider: from here on the pipeline works on files
        "validate": make_validate_stage(providers),  # only for the output licence
        "optimize": optimize,
        "catalog": make_catalog_stage(providers),  # only for the output licence
        "kit_assemble": kit_assemble,  # a kit's parts together, for the kit gate
    }
