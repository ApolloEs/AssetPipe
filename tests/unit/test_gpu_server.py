"""gpu/server.py's plain parts: request checks and the concept prompt. Its models
need a GPU and load only in main(), so importing it here needs no torch."""

from __future__ import annotations

import base64
import importlib.util

import pytest

from assetpipe.config import PROJECT_ROOT

spec = importlib.util.spec_from_file_location("gpu_server", PROJECT_ROOT / "gpu" / "server.py")
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"x" * 10).decode()


def test_importing_the_server_needs_no_gpu_libraries() -> None:
    # Loaded above in an environment without torch or diffusers: only main() imports them
    assert not any(hasattr(server, name) for name in ("torch", "diffusers", "o_voxel"))


def test_the_concept_prompt_asks_for_one_whole_object_on_a_plain_background() -> None:
    prompt = server.concept_prompt("  a wooden rocking horse. ")
    assert prompt.startswith("a wooden rocking horse. A single object")
    assert "plain light grey background" in prompt


def test_a_valid_concepts_request() -> None:
    assert server.parse_concepts({"prompt": " a crate ", "n": 4, "seed": 7}) == ("a crate", 4, 7)


@pytest.mark.parametrize(
    "body",
    [None, [], {"prompt": "", "n": 1, "seed": 0}, {"prompt": "x", "n": 5, "seed": 0},
     {"prompt": "x", "n": True, "seed": 0}, {"prompt": "x", "n": 1, "seed": -1},
     {"prompt": "x" * 2001, "n": 1, "seed": 0}],
)
def test_bad_concepts_requests_are_refused(body) -> None:
    with pytest.raises(server.BadRequest):
        server.parse_concepts(body)


def test_a_valid_mesh_request_and_its_default_target() -> None:
    image, seed, target, kind = server.parse_mesh({"image": PNG, "seed": 3, "target_triangles": 30000,
                                                   "pipeline_type": "512"})
    assert image.startswith(b"\x89PNG") and (seed, target, kind) == (3, 30000, "512")
    assert server.parse_mesh({"image": PNG, "seed": 3, "target_triangles": None,
                              "pipeline_type": "1024_cascade"})[2] == server.DEFAULT_TARGET_TRIANGLES


@pytest.mark.parametrize(
    "change",
    [{"image": "not base64!"}, {"image": base64.b64encode(b"GIF89a").decode()},
     {"seed": "3"}, {"target_triangles": 10}, {"pipeline_type": "1536_cascade"}],
)
def test_bad_mesh_requests_are_refused(change: dict) -> None:
    body = {"image": PNG, "seed": 3, "target_triangles": 30000, "pipeline_type": "512", **change}
    with pytest.raises(server.BadRequest):
        server.parse_mesh(body)


class FakeDist:
    def __init__(self, name: str, version: str) -> None:
        self.metadata = {"Name": name}
        self.version = version


def test_non_commercial_components_are_found_by_package_name() -> None:
    installed = [FakeDist("torch", "2.6.0"), FakeDist("nvdiffrast", "0.4.0"),
                 FakeDist("cumesh", "0.1"), FakeDist("nvdiffrec_render", "1.0")]
    found = server.noncommercial_components(installed)
    assert [c["name"] for c in found] == ["nvdiffrast", "nvdiffrec_render"]
    assert all("non-commercial" in c["licence"] for c in found)
    assert server.noncommercial_components([FakeDist("torch", "2.6.0")]) == []
