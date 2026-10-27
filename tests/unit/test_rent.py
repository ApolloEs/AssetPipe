"""gpu/rent.py, the manual command line, with a fake vast.ai: no account, no money."""

from __future__ import annotations

import importlib.util

import pytest

from assetpipe.config import PROJECT_ROOT
from assetpipe.gpuhost.vast import OfferGone

spec = importlib.util.spec_from_file_location("rent", PROJECT_ROOT / "gpu" / "rent.py")
rent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rent)


class FakeVast:
    def __init__(self, *, gone: set[int] = frozenset(), statuses: list[dict] | None = None) -> None:
        self.gone, self.statuses = set(gone), list(statuses or [{"actual_status": "running"}])
        self.created: list[int] = []
        self.destroyed: list[int] = []

    def create(self, offer_id, payload):
        self.created.append(offer_id)
        if offer_id in self.gone:
            raise OfferGone(f"offer {offer_id} is no longer available")
        self.payload = payload
        return 58

    def instance(self, instance_id):
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return {"id": instance_id, "gpu_name": "RTX 3090", "dph_total": 0.3, **status}

    def destroy(self, instance_id):
        self.destroyed.append(instance_id)


def test_the_token_is_read_from_env_without_quotes(tmp_path) -> None:
    env = tmp_path / ".env"
    env.write_text('HF_TOKEN="hf_abc"\nGPU_IMAGE=\n', encoding="utf-8")
    assert rent.hf_token(env) == "hf_abc"
    assert rent.env_value("GPU_IMAGE", env) is None
    env.write_text("OTHER=1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="HF_TOKEN"):
        rent.hf_token(env)


def test_an_instance_queued_instead_of_started_is_destroyed(monkeypatch) -> None:
    monkeypatch.setattr(rent.time, "sleep", lambda s: None)
    fake = FakeVast(statuses=[{"actual_status": "loading", "intended_status": "stopped", "status_msg": "queued"}])
    with pytest.raises(OfferGone, match="queued"):
        rent.wait_running(fake, 58)
    assert fake.destroyed == [58]


@pytest.fixture
def up(tmp_path, monkeypatch):
    """cmd_up with everything outside faked; returns the fake vast.ai."""
    fake = FakeVast(gone={1})
    monkeypatch.setattr(rent, "STATE", tmp_path)
    monkeypatch.setattr(rent, "INSTANCE_FILE", tmp_path / "instance.json")
    monkeypatch.setattr(rent, "env_value", lambda name: "someone/assetpipe-gpu:abc" if name == "GPU_IMAGE" else None)
    monkeypatch.setattr(rent, "hf_token", lambda: "hf_x")
    monkeypatch.setattr(rent, "check_token", lambda token: "someone")
    monkeypatch.setattr(rent, "vast_client", lambda: fake)
    monkeypatch.setattr(rent.time, "sleep", lambda s: None)
    return fake


def test_up_skips_a_gone_offer_and_rents_the_image_it_is_given(up, monkeypatch) -> None:
    monkeypatch.setattr(rent, "reachable", lambda addresses: ("10.0.0.1", 2222))
    prepared = []
    monkeypatch.setattr(rent.hosts, "prepare", lambda *args: prepared.append(args))
    rent.cmd_up(rent.argparse.Namespace(offer=[1, 2], from_scratch=False))
    assert up.created == [1, 2]
    assert up.payload["image"] == "someone/assetpipe-gpu:abc"
    record = rent.load_instance()
    assert (record["id"], record["host"], record["port"]) == (58, "10.0.0.1", 2222)
    assert prepared[0][4] == "weights"  # the prebuilt image only downloads the weights


def test_an_instance_ssh_never_reaches_is_still_on_record_for_down(up, monkeypatch) -> None:
    def unreachable(addresses):
        raise SystemExit("could not reach the instance over SSH")

    monkeypatch.setattr(rent, "reachable", unreachable)
    with pytest.raises(SystemExit, match="could not reach"):
        rent.cmd_up(rent.argparse.Namespace(offer=[2], from_scratch=False))
    assert rent.load_instance()["id"] == 58
