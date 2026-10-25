"""gpu/rent.py's logic with a fake vastai: no account, no money."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import urllib.error

import pytest

from assetpipe.config import PROJECT_ROOT

spec = importlib.util.spec_from_file_location("rent", PROJECT_ROOT / "gpu" / "rent.py")
rent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rent)


class FakeVast:
    """Replays vastai --raw answers by subcommand and records every call."""

    def __init__(self, answers: dict[str, list]) -> None:
        self.answers = answers
        self.calls: list[list[str]] = []

    def __call__(self, cmd):
        self.calls.append(list(cmd))
        key = " ".join(cmd[1:3])
        queue = self.answers.get(key, [None])
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        return subprocess.CompletedProcess(cmd, 0, json.dumps(answer).encode() if answer is not None else b"", b"")

    def destroyed(self) -> list[str]:
        return [c[3] for c in self.calls if c[1:3] == ["destroy", "instance"]]


def offer(id: int, dph: float, cap: int) -> dict:
    return {"id": id, "dph_total": dph, "compute_cap": cap, "gpu_name": "RTX", "reliability": 0.99,
            "cpu_ram": 65536, "cpu_cores_effective": 16, "inet_down": 900}


def test_offers_are_cheapest_first_and_only_ampere_or_ada() -> None:
    rows = [offer(1, 0.40, 890), offer(2, 0.30, 1200), offer(3, 0.28, 860), offer(4, 0.90, 800)]
    assert [o["id"] for o in rent.suitable(rows)] == [3, 1, 4]  # the Blackwell 5090 is left out
    mining = {**offer(5, 0.10, 800), "gpu_name": "CMP 170HX"}
    assert rent.suitable([mining]) == []


def test_a_start_that_comes_back_queued_is_destroyed_at_once() -> None:
    """The lost Czech 4090: created, but the GPU went to someone else."""
    fake = FakeVast({"create instance": [{"success": False, "new_contract": 55}]})
    with pytest.raises(rent.OfferGone):
        rent.create(fake, 41644200, poll=0)
    assert fake.destroyed() == ["55"]


def test_an_offer_refused_outright_creates_nothing() -> None:
    """With --cancel-unavail, a taken offer is an error and no instance exists."""
    fake = FakeVast({"create instance": [{"success": False, "error": "no_such_ask"}]})
    with pytest.raises(rent.OfferGone, match="no longer available"):
        rent.create(fake, 1, poll=0)
    assert fake.destroyed() == []
    assert "--cancel-unavail" in fake.calls[0]


def test_an_instance_left_stopped_is_destroyed_too() -> None:
    fake = FakeVast({
        "create instance": [{"success": True, "new_contract": 56}],
        "show instance": [{"actual_status": "loading", "intended_status": "stopped"}],
    })
    with pytest.raises(rent.OfferGone):
        rent.create(fake, 1, poll=0)
    assert fake.destroyed() == ["56"]


def test_a_running_instance_is_returned() -> None:
    fake = FakeVast({
        "create instance": [{"success": True, "new_contract": 57}],
        "show instance": [{"actual_status": "loading", "intended_status": "running"},
                          {"actual_status": "running", "intended_status": "running", "id": 57}],
    })
    assert rent.create(fake, 1, poll=0)["id"] == 57
    assert fake.destroyed() == []


def test_direct_ssh_is_preferred_over_the_proxy() -> None:
    direct = {"public_ipaddr": "50.1.2.3", "ports": {"22/tcp": [{"HostPort": "21031"}]},
              "ssh_host": "ssh2.vast.ai", "ssh_port": 33230}
    assert rent.ssh_addresses(direct) == [("50.1.2.3", 21031), ("ssh2.vast.ai", 33230)]
    assert rent.ssh_addresses({**direct, "ports": {}}) == [("ssh2.vast.ai", 33230)]


def test_the_token_is_read_from_env_without_quotes(tmp_path) -> None:
    env = tmp_path / ".env"
    env.write_text('A=1\nHF_TOKEN="hf_abc"\n', encoding="utf-8")
    assert rent.hf_token(env) == "hf_abc"
    env.write_text("HF_TOKEN=\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="not set"):
        rent.hf_token(env)


def fake_opener(statuses: dict[str, int]):
    def opener(request, timeout, context):
        url = request.full_url
        for part, status in statuses.items():
            if part in url and status != 200:
                raise urllib.error.HTTPError(url, status, "no", {}, io.BytesIO(b""))
        if "auth-check" in url:
            return io.BytesIO(b"")  # Hugging Face answers this one with no JSON body
        return io.BytesIO(json.dumps({"name": "someone"}).encode())
    return opener


def test_the_token_check_names_what_is_wrong() -> None:
    assert rent.check_token("hf_x", fake_opener({})) == "someone"
    with pytest.raises(SystemExit, match="rejected HF_TOKEN"):
        rent.check_token("hf_hf_x", fake_opener({"whoami": 401}))
    with pytest.raises(SystemExit, match="cannot read"):
        rent.check_token("hf_x", fake_opener({"auth-check": 403}))


def test_the_prebuilt_image_only_downloads_weights() -> None:
    assert "setup.sh weights" in rent.start_command("weights")
    assert "setup.sh all" in rent.start_command("all")
    assert "server.py" in rent.start_command("weights")


def test_an_instance_ssh_never_reaches_is_still_on_record_for_down(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(rent, "STATE", tmp_path)
    monkeypatch.setattr(rent, "INSTANCE_FILE", tmp_path / "instance.json")
    monkeypatch.setattr(rent, "env_value", lambda name: "someone/assetpipe-gpu:abc")
    monkeypatch.setattr(rent, "hf_token", lambda: "hf_x")
    monkeypatch.setattr(rent, "check_token", lambda token: "someone")
    monkeypatch.setattr(rent, "create", lambda runner, offer, image: {"id": 58, "gpu_name": "L4", "dph_total": 0.39})

    def unreachable(addresses):
        raise SystemExit("could not reach the instance over SSH")

    monkeypatch.setattr(rent, "reachable", unreachable)
    with pytest.raises(SystemExit, match="could not reach"):
        rent.cmd_up(rent.argparse.Namespace(offer=[1], from_scratch=False))
    assert rent.load_instance()["id"] == 58


def test_prepare_uploads_the_rasterizer_and_its_patch_with_lf_endings(tmp_path, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(rent, "run", lambda cmd, **kwargs: calls.append(list(cmd)))
    monkeypatch.setattr(rent, "STATE", tmp_path)
    rent.prepare("host", 22, "hf_x", "weights")
    scp = next(c for c in calls if c[0] == "scp")
    sent = [p.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] for p in scp[-1 - len(rent.UPLOADS):-1]]
    assert set(sent) >= {"setup.sh", "server.py", "uvraster.py", "o-voxel-uvraster.patch"}
    assert all(rent.CRLF not in (tmp_path / "upload" / name).read_bytes() for name in rent.UPLOADS)


def test_create_rents_the_image_it_is_given() -> None:
    fake = FakeVast({
        "create instance": [{"success": True, "new_contract": 58}],
        "show instance": [{"actual_status": "running", "intended_status": "running", "id": 58}],
    })
    rent.create(fake, 1, "someone/assetpipe-gpu:abc", poll=0)
    create_call = fake.calls[0]
    assert create_call[create_call.index("--image") + 1] == "someone/assetpipe-gpu:abc"


def test_settings_are_read_from_env_unquoted(tmp_path) -> None:
    env = tmp_path / ".env"
    env.write_text("GPU_IMAGE='someone/assetpipe-gpu:abc'\nEMPTY=\n", encoding="utf-8")
    assert rent.env_value("GPU_IMAGE", env) == "someone/assetpipe-gpu:abc"
    assert rent.env_value("EMPTY", env) is None
    assert rent.env_value("MISSING", env) is None
