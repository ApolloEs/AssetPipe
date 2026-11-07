"""Settings loading and the timing rules between lease, heartbeat and sweep."""

from __future__ import annotations

import pytest

from assetpipe.config import ConfigError, load_settings

BASE = {"DATABASE_URL": "postgresql+psycopg://u:p@localhost:5432/db"}


def test_defaults() -> None:
    settings = load_settings(BASE)
    assert (settings.lease_seconds, settings.heartbeat_seconds, settings.sweep_seconds) == (
        60,
        15,
        30,
    )


def test_sweep_defaults_to_half_of_a_custom_lease() -> None:
    settings = load_settings({**BASE, "LEASE_SECONDS": "90", "HEARTBEAT_SECONDS": "30"})
    assert settings.sweep_seconds == 45


def test_sweep_longer_than_the_lease_is_rejected() -> None:
    with pytest.raises(ConfigError, match="SWEEP_SECONDS"):
        load_settings({**BASE, "SWEEP_SECONDS": "61"})


def test_heartbeat_over_a_third_of_the_lease_is_rejected() -> None:
    with pytest.raises(ConfigError, match="HEARTBEAT_SECONDS"):
        load_settings({**BASE, "HEARTBEAT_SECONDS": "21"})


def test_every_problem_is_reported_at_once() -> None:
    with pytest.raises(ConfigError) as caught:
        load_settings({"LEASE_SECONDS": "soon", "SWEEP_SECONDS": "0"})
    message = str(caught.value)
    assert "DATABASE_URL is required" in message
    assert "LEASE_SECONDS must be an integer" in message
    assert "SWEEP_SECONDS must be positive" in message


def test_the_classifier_settings_default_to_offline() -> None:
    settings = load_settings(BASE)
    assert settings.anthropic_api_key is None
    assert settings.llm_keys == {}


def test_every_api_key_variable_is_offered_to_models_yaml() -> None:
    settings = load_settings({**BASE, "ANTHROPIC_API_KEY": " sk-a ", "OPENROUTER_API_KEY": "sk-or",
                              "EMPTY_API_KEY": " ", "HF_TOKEN": "hf"})
    assert settings.llm_keys == {"ANTHROPIC_API_KEY": "sk-a", "OPENROUTER_API_KEY": "sk-or"}
    assert "sk-or" not in repr(settings)


def test_the_api_key_never_appears_in_repr() -> None:
    settings = load_settings({**BASE, "ANTHROPIC_API_KEY": "sk-ant-secret"})
    assert settings.anthropic_api_key == "sk-ant-secret"
    assert "sk-ant-secret" not in repr(settings)


def test_real_generation_is_off_by_default_and_ships_proprietary() -> None:
    settings = load_settings(BASE)
    assert settings.gpu_url is None
    assert settings.trellis_pipeline_type == "512"
    assert settings.generated_output_licence == "LicenseRef-Proprietary"


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"TRELLIS_PIPELINE_TYPE": "1536_cascade"}, "TRELLIS_PIPELINE_TYPE"),
        ({"GENERATED_OUTPUT_LICENCE": "all rights reserved"}, "SPDX"),
        ({"GPU_URL": "gpu-tunnel:8100"}, "GPU_URL"),
    ],
)
def test_bad_generation_settings_are_refused(env: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_settings({**BASE, **env})


def test_renting_defaults_rent_at_one_and_set_no_limit() -> None:
    settings = load_settings(BASE)
    assert settings.worker_role == "general"
    assert (settings.gpu_batch_start, settings.gpu_idle_minutes, settings.gpu_gate_grace_minutes) == (1, 10, 15)
    assert settings.gpu_max_dph is None and settings.gpu_daily_budget_usd is None
    assert settings.gpu_max_session_hours is None and settings.gpu_batch_max_wait_minutes is None


def test_caps_are_numbers_when_set() -> None:
    settings = load_settings({**BASE, "GPU_MAX_DPH": "0.4", "GPU_DAILY_BUDGET_USD": "3",
                              "GPU_BATCH_MAX_WAIT_MINUTES": "30"})
    assert (settings.gpu_max_dph, settings.gpu_daily_budget_usd, settings.gpu_batch_max_wait_minutes) == (0.4, 3.0, 30)


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"WORKER_ROLE": "everything"}, "WORKER_ROLE must be one of"),
        ({"WORKER_ROLE": "gpu"}, "WORKER_ROLE=gpu needs GPU_URL"),
        ({"GPU_MAX_DPH": "cheap"}, "GPU_MAX_DPH must be a number"),
        ({"GPU_DAILY_BUDGET_USD": "0"}, "must be positive, or unset"),
        ({"GPU_BATCH_START": "0"}, "GPU_BATCH_START must be at least 1"),
    ],
)
def test_bad_renting_settings_are_refused(env: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_settings({**BASE, **env})


def test_the_vast_key_and_hf_token_never_appear_in_repr() -> None:
    settings = load_settings({**BASE, "VAST_API_KEY": "vast-secret", "HF_TOKEN": "hf_secret", "SECRET_KEY": "s3"})
    assert "vast-secret" not in repr(settings) and "hf_secret" not in repr(settings) and "s3" not in repr(settings)
