"""The rented machine over SSH: gpuhost.host, with a fake runner."""

from __future__ import annotations

import subprocess

from assetpipe.gpuhost import host as hosts


def access(tmp_path) -> hosts.Access:
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    for name in hosts.UPLOADS:
        (gpu / name).write_bytes(b"line one\r\nline two\r\n")
    return hosts.Access(key=tmp_path / "key", state_dir=tmp_path / "state", gpu_dir=gpu)


def test_direct_ssh_is_preferred_over_the_proxy() -> None:
    instance = {"public_ipaddr": "1.2.3.4", "ports": {"22/tcp": [{"HostPort": "40022"}]},
                "ssh_host": "ssh5.vast.ai", "ssh_port": 12345}
    assert hosts.ssh_addresses(instance) == [("1.2.3.4", 40022), ("ssh5.vast.ai", 12345)]
    assert hosts.ssh_addresses({"ssh_host": "ssh5.vast.ai", "ssh_port": 1}) == [("ssh5.vast.ai", 1)]


def test_the_prebuilt_image_only_downloads_weights() -> None:
    assert "setup.sh weights" in hosts.start_command("weights")
    assert "setup.sh all" in hosts.start_command("all")
    assert "server.py" in hosts.start_command("weights")


def test_prepare_uploads_gpu_files_with_lf_endings_and_sends_the_token_by_stdin(tmp_path) -> None:
    calls = []

    def runner(cmd, *, input=None, check=True, timeout=None):
        calls.append((list(cmd), input))
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    acc = access(tmp_path)
    hosts.prepare(acc, "host", 22, "hf_secret", "weights", runner)
    scp = next(c for c, _ in calls if c[0] == "scp")
    sent = {p.replace("\\", "/").rsplit("/", 1)[-1] for p in scp[-1 - len(hosts.UPLOADS):-1]}
    assert sent == set(hosts.UPLOADS)
    assert all(b"\r\n" not in (acc.state_dir / "upload" / n).read_bytes() for n in hosts.UPLOADS)
    assert not any("hf_secret" in " ".join(c) for c, _ in calls)
    assert any(i == b"hf_secret" for _, i in calls)
    assert "setup.sh weights" in " ".join(calls[-1][0])


def test_ssh_never_prompts_and_keeps_our_own_known_hosts(tmp_path) -> None:
    cmd = access(tmp_path).ssh("host", 22, "true")
    assert "BatchMode=yes" in cmd and f"UserKnownHostsFile={tmp_path / 'state' / 'known_hosts'}" in cmd


def test_the_tunnel_forwards_the_server_port_with_keepalives(tmp_path) -> None:
    command = hosts.Tunnel(access(tmp_path), "1.2.3.4", 40022)._command()
    assert "0.0.0.0:8100:127.0.0.1:8100" in command
    assert "ExitOnForwardFailure=yes" in command and "ServerAliveInterval=15" in command
