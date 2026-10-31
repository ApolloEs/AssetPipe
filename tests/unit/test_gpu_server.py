"""gpu/server.py's plain parts: request checks and the concept prompt. Its models
need a GPU and load only in main(), so importing it here needs no torch."""

from __future__ import annotations

import base64
import importlib.util
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from assetpipe.config import PROJECT_ROOT
from assetpipe.generation import TRELLIS_PIPELINE_TYPES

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


def test_the_concept_prompt_asks_for_every_part_to_show() -> None:
    # TRELLIS.2 guesses what the one image hides: a leg behind the body goes missing
    assert "every part clearly visible and none hidden behind another" in server.concept_prompt("a spider")
    assert server.TEMPLATE_VERSION == "2"


def test_an_edit_puts_the_instruction_first_and_keeps_the_object() -> None:
    prompt = server.edit_prompt(" show all eight legs. ", "a black spider.")
    assert prompt.startswith("show all eight legs. Keep everything else about the object the same: a black spider.")


def test_a_view_names_its_side() -> None:
    assert server.view_prompt("back", "a spider").startswith("The same object seen from behind")


def test_a_valid_edit_request() -> None:
    image, instruction, prompt, n, seed = server.parse_edit(
        {"image": PNG, "instruction": " longer handles ", "prompt": "a crate", "n": 2, "seed": 5})
    assert image.startswith(b"\x89PNG") and (instruction, prompt, n, seed) == ("longer handles", "a crate", 2, 5)


@pytest.mark.parametrize("change", [{"instruction": ""}, {"instruction": "x" * 501}, {"image": "nope!"}, {"n": 9}])
def test_bad_edit_requests_are_refused(change: dict) -> None:
    body = {"image": PNG, "instruction": "x", "prompt": "a crate", "n": 1, "seed": 0, **change}
    with pytest.raises(server.BadRequest):
        server.parse_edit(body)


def test_a_valid_views_request_and_bad_ones() -> None:
    assert server.parse_views({"image": PNG, "prompt": "a spider", "views": ["back", "top"], "seed": 1})[2] == ["back", "top"]
    for views in ([], ["under"], ["back", "side", "top", "back"], "back"):
        with pytest.raises(server.BadRequest):
            server.parse_views({"image": PNG, "prompt": "a spider", "views": views, "seed": 1})


def test_the_server_takes_every_resolution_the_pipeline_sends() -> None:
    assert server.PIPELINE_TYPES == TRELLIS_PIPELINE_TYPES


class FakeModels:
    """Models without a GPU: a mesh and what making it measured."""

    STATS = {"sampled_faces": 2_400_000, "sample_seconds": 61.2, "export_seconds": 12.0, "peak_vram_gb": 17.9}

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.busy = False
        self.versions = {"trellis2-4b": "bbb"}
        self.asked: list[tuple] = []

    def mesh(self, png: bytes, seed: int, target: int, pipeline_type: str, workdir: Path) -> tuple[bytes, dict]:
        self.asked.append((seed, target, pipeline_type))
        return b"glTF fake", dict(self.STATS)


def test_a_mesh_reply_carries_what_making_it_measured() -> None:
    state = server.State()
    state.models = FakeModels()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(state))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        body = {"image": PNG, "seed": 3, "target_triangles": 30000, "pipeline_type": "1024"}
        request = urllib.request.Request(
            f"http://127.0.0.1:{httpd.server_port}/mesh", data=json.dumps(body).encode(), method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            assert response.read() == b"glTF fake"
            assert json.loads(response.headers["X-Mesh-Stats"]) == FakeModels.STATS
            assert float(response.headers["X-GPU-Seconds"]) >= 0
        assert state.models.asked == [(3, 30000, "1024")]
    finally:
        httpd.shutdown()
