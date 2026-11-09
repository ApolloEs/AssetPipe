"""models.yaml: which model each role uses, with which prompt, at what price.

Read by the classifier, the judges and the cost records. Two parts:

- models: a key per model, each with a backend ("anthropic" for any Claude
  model, "openai_compatible" for anything that speaks /chat/completions:
  OpenAI, OpenRouter, a local Ollama, vLLM or LM Studio), its id, an optional
  base_url and api_key_env, how it should think, and its price. A model with
  no price is recorded as unpriced, never guessed.
- roles: classifier, concept_judge, asset_judge and kit_planner, each naming a
  model key and a prompt file under prompts/. A judge role also carries auto_threshold
  and auto: auto mode is offered only once you set auto: true, after reading
  the eval and the dashboard.

A role's version is its model key, the model id, the prompt file and a hash of
the prompt's text. Agreement is counted per version, so editing a prompt
starts a new record by itself and never mixes with the old one.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from assetpipe.config import PROJECT_ROOT

MODELS_FILE = PROJECT_ROOT / "models.yaml"
BACKENDS = ("anthropic", "openai_compatible")
ROLES = ("classifier", "concept_judge", "asset_judge", "kit_planner")
JUDGE_ROLES = ("concept_judge", "asset_judge")
# How a Claude model is asked to think. Models differ: Haiku 5.5 accepts
# "disabled" at low effort, Sonnet 5.5 refuses it and takes "between_tools",
# Opus 5.5 always thinks ("adaptive"). Ignored by openai_compatible.
THINKING = ("adaptive", "disabled", "between_tools")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_AUTO_THRESHOLD = 0.8


class ModelsError(Exception):
    """models.yaml is malformed, or names something that does not exist."""


@dataclass(frozen=True)
class TokenPrice:
    input_per_mtok: float
    output_per_mtok: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1_000_000


@dataclass(frozen=True)
class ModelSpec:
    key: str
    backend: str
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    thinking: str = "adaptive"
    effort: str | None = None
    price: TokenPrice | None = None

    @property
    def billed_as(self) -> str:
        """The cost_events provider: "anthropic" for Claude, the model key otherwise."""
        return "anthropic" if self.backend == "anthropic" else self.key


@dataclass(frozen=True)
class RoleSpec:
    name: str
    model: str  # a key of models
    prompt: Path  # absolute
    prompt_text: str
    auto_threshold: float = DEFAULT_AUTO_THRESHOLD
    auto: bool = False


@dataclass(frozen=True)
class LlmConfig:
    models: dict[str, ModelSpec]
    roles: dict[str, RoleSpec]

    def role(self, name: str, model: str | None = None) -> tuple[RoleSpec, ModelSpec]:
        """A role and its model. model overrides the role's own (the eval compares models)."""
        role = self.roles[name]
        key = model or role.model
        if key not in self.models:
            raise ModelsError(f"no model {key!r} in models.yaml")
        return role, self.models[key]

    def version(self, name: str, model: str | None = None) -> str:
        role, spec = self.role(name, model)
        digest = hashlib.sha256(role.prompt_text.encode("utf-8")).hexdigest()[:8]
        return f"{spec.key}@{spec.model}+{role.prompt.name}@{digest}"

    def prices(self) -> dict[str, TokenPrice]:
        """Prices by model id, as cost events record the model."""
        return {spec.model: spec.price for spec in self.models.values() if spec.price is not None}


def _price(key: str, raw: Any) -> TokenPrice | None:
    if raw is None:
        return None
    try:
        price = TokenPrice(float(raw["input_per_mtok"]), float(raw["output_per_mtok"]))
    except (KeyError, TypeError, ValueError):
        raise ModelsError(f"{key}: price needs numeric input_per_mtok and output_per_mtok") from None
    if price.input_per_mtok < 0 or price.output_per_mtok < 0:
        raise ModelsError(f"{key}: a price cannot be negative")
    return price


def _model(key: str, raw: Any) -> ModelSpec:
    if not isinstance(raw, dict):
        raise ModelsError(f"model {key}: must be a mapping")
    backend = raw.get("backend")
    if backend not in BACKENDS:
        raise ModelsError(f"model {key}: backend must be one of {', '.join(BACKENDS)}")
    model = raw.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ModelsError(f"model {key}: needs a model id")
    base_url = raw.get("base_url")
    if backend == "openai_compatible" and not base_url:
        raise ModelsError(f"model {key}: an openai_compatible model needs a base_url")
    thinking = raw.get("thinking", "adaptive")
    if thinking not in THINKING:
        raise ModelsError(f"model {key}: thinking must be one of {', '.join(THINKING)}")
    effort = raw.get("effort")
    if effort is not None and effort not in EFFORTS:
        raise ModelsError(f"model {key}: effort must be one of {', '.join(EFFORTS)}")
    return ModelSpec(
        key=key, backend=backend, model=model.strip(),
        base_url=str(base_url).rstrip("/") if base_url else None,
        api_key_env=raw.get("api_key_env") or None,
        thinking=thinking, effort=effort, price=_price(key, raw.get("price")),
    )


def _role(name: str, raw: Any, models: dict[str, ModelSpec], root: Path) -> RoleSpec:
    if not isinstance(raw, dict):
        raise ModelsError(f"role {name}: must be a mapping")
    model = raw.get("model")
    if model not in models:
        raise ModelsError(f"role {name}: no model {model!r} in models")
    prompt = (root / str(raw.get("prompt", ""))).resolve()
    if not raw.get("prompt") or not prompt.is_file():
        raise ModelsError(f"role {name}: prompt file {raw.get('prompt')!r} not found")
    try:
        threshold = float(raw.get("auto_threshold", DEFAULT_AUTO_THRESHOLD))
    except (TypeError, ValueError):
        raise ModelsError(f"role {name}: auto_threshold must be a number") from None
    if not 0 < threshold <= 1:
        raise ModelsError(f"role {name}: auto_threshold must be above 0 and at most 1")
    auto = raw.get("auto", False)
    if not isinstance(auto, bool):
        raise ModelsError(f"role {name}: auto must be true or false")
    if auto and name not in JUDGE_ROLES:
        raise ModelsError(f"role {name}: only a judge has an auto mode")
    return RoleSpec(name=name, model=model, prompt=prompt, prompt_text=prompt.read_text(encoding="utf-8"),
                    auto_threshold=threshold, auto=auto)


def parse_models(raw: str, root: Path) -> LlmConfig:
    """root: where prompt paths are read from (models.yaml's folder)."""
    data = yaml.safe_load(raw) or {}
    if not isinstance(data, dict) or not isinstance(data.get("models"), dict) \
            or not isinstance(data.get("roles"), dict):
        raise ModelsError("models.yaml needs a models mapping and a roles mapping")
    models = {str(key): _model(str(key), value) for key, value in data["models"].items()}
    # Cost events name the model id, so one id must have one price
    priced: dict[str, ModelSpec] = {}
    for spec in models.values():
        if spec.price is None:
            continue
        first = priced.setdefault(spec.model, spec)
        if first.price != spec.price:
            raise ModelsError(f"{spec.model} has two different prices ({first.key} and {spec.key})")
    unknown = set(data["roles"]) - set(ROLES)
    if unknown:
        raise ModelsError(f"unknown role(s): {', '.join(sorted(map(str, unknown)))}")
    missing = set(ROLES) - set(data["roles"])
    if missing:
        raise ModelsError(f"missing role(s): {', '.join(sorted(missing))}")
    roles = {name: _role(name, data["roles"][name], models, root) for name in ROLES}
    return LlmConfig(models=models, roles=roles)


@cache
def load_models(path: Path = MODELS_FILE) -> LlmConfig:
    """Read once per process: an edited file or prompt takes effect at the next restart."""
    return parse_models(path.read_text(encoding="utf-8"), path.parent)
