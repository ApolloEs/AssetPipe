"""A GLB loaded for checking: geometry as stored, plus the file's own structure.

Clauses need two views of the same mesh:

- as stored: glTF repeats a vertex wherever its normal or UV differs (every
  UV seam), so attributes and UV islands are checked on these vertices;
- welded: the same surface with vertices merged by position only, so
  topology (manifold, holes, winding, components) is judged on the shape,
  not on how the file splits it for texturing.

Loaded with process=False throughout: trimesh would otherwise merge and
clean on load, hiding exactly the defects the contract must catch.
"""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image

# Positions closer than this are the same point when welding (1 micrometre).
WELD_DECIMALS = 6


@dataclass(frozen=True)
class Welded:
    vertices: np.ndarray  # (n, 3)
    faces: np.ndarray  # (m, 3), indices into vertices


@dataclass(frozen=True, eq=False)
class LoadedAsset:
    path: Path
    file_bytes: int
    gltf: dict[str, Any]  # the JSON chunk: nodes, materials, images...
    vertices: np.ndarray  # (n, 3) world space, glTF axes (Y up), metres
    faces: np.ndarray  # (m, 3)
    normals: np.ndarray | None  # (n, 3) as stored, if the file has them
    uv: np.ndarray | None  # (n, 2) TEXCOORD_0, if every primitive has one
    image_sizes: tuple[tuple[int, int], ...]  # (width, height) of each embedded image
    # TEXCOORD_1 (lightmap UVs) and the triangles over them, read from the
    # glTF itself: trimesh loads only TEXCOORD_0. None if any primitive lacks it.
    lightmap_uv: np.ndarray | None = None  # (k, 2)
    lightmap_faces: np.ndarray | None = None  # (j, 3), indices into lightmap_uv
    tangents: np.ndarray | None = None  # (k, 4) TANGENT as stored, if every primitive has it

    @cached_property
    def welded(self) -> Welded:
        rounded = np.round(self.vertices, WELD_DECIMALS)
        unique, inverse = np.unique(rounded, axis=0, return_inverse=True)
        return Welded(vertices=unique, faces=inverse.reshape(-1)[self.faces])

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    @property
    def extent(self) -> np.ndarray:
        low, high = self.bounds
        return high - low


def load_asset(path: Path) -> LoadedAsset:
    data = path.read_bytes()
    gltf, binary = _glb_chunks(data)

    # Ask the file, not trimesh: trimesh computes normals when the file has none.
    has_normals = all(
        "NORMAL" in primitive["attributes"]
        for mesh in gltf.get("meshes", [])
        for primitive in mesh["primitives"]
    )

    scene = trimesh.load(path, force="scene", process=False)
    vertices, faces, normals, uvs = [], [], [], []
    offset = 0
    # Walk the nodes by hand: scene.dump() would apply the transforms but drop
    # the stored normals, and trimesh would then compute its own.
    for node in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node]
        geometry = scene.geometry[geometry_name]
        if not isinstance(geometry, trimesh.Trimesh):
            continue
        vertices.append(trimesh.transform_points(geometry.vertices, transform))
        faces.append(geometry.faces + offset)
        offset += len(geometry.vertices)
        if has_normals:
            # Normals transform by the inverse transpose, then back to unit length.
            normal_matrix = np.linalg.inv(transform[:3, :3]).T
            moved = geometry.vertex_normals @ normal_matrix.T
            normals.append(moved / np.linalg.norm(moved, axis=1, keepdims=True))
        uvs.append(getattr(geometry.visual, "uv", None))
    if not vertices:
        raise ValueError(f"{path.name} contains no triangle mesh")

    return LoadedAsset(
        path=path,
        file_bytes=len(data),
        gltf=gltf,
        vertices=np.vstack(vertices).astype(np.float64),
        faces=np.vstack(faces).astype(np.int64),
        normals=np.vstack(normals) if has_normals else None,
        uv=np.vstack(uvs) if all(u is not None for u in uvs) else None,
        image_sizes=_image_sizes(gltf, binary),
        **_lightmap_uvs(gltf, binary),
        tangents=_stacked_attribute(gltf, binary, "TANGENT"),
    )


def read_gltf_json(path: Path) -> dict[str, Any]:
    """Just the JSON chunk of a GLB: structure and counts, without decoding any
    mesh data (which may be quantized or compressed)."""
    gltf, _binary = _glb_chunks(path.read_bytes())
    return gltf


def _glb_chunks(data: bytes) -> tuple[dict[str, Any], bytes]:
    magic, _version, _length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError("not a GLB file")
    json_length, _ = struct.unpack_from("<I4s", data, 12)
    gltf = json.loads(data[20 : 20 + json_length])
    offset = 20 + json_length
    binary = b""
    if offset + 8 <= len(data):
        bin_length, kind = struct.unpack_from("<I4s", data, offset)
        if kind == b"BIN\x00":
            binary = data[offset + 8 : offset + 8 + bin_length]
    return gltf, binary


# glTF accessor component types this reader decodes, and their numpy types.
_COMPONENTS = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_accessor(gltf: dict[str, Any], binary: bytes, index: int) -> np.ndarray:
    """One accessor's values as an (count, width) array, from the GLB's buffer.

    Plain and interleaved (byteStride) data. Normalized integers are scaled
    to 0-1, as a loader would. Sparse and compressed accessors are not read:
    normalize never writes them.
    """
    accessor = gltf["accessors"][index]
    dtype = np.dtype(_COMPONENTS[accessor["componentType"]]).newbyteorder("<")
    width = _WIDTHS[accessor["type"]]
    count = accessor["count"]
    view = gltf["bufferViews"][accessor["bufferView"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = view.get("byteStride", dtype.itemsize * width)
    rows = np.ndarray(
        shape=(count, width), dtype=dtype, buffer=binary, offset=start,
        strides=(stride, dtype.itemsize),
    )
    values = rows.astype(np.float64 if dtype.kind == "f" or accessor.get("normalized") else np.int64)
    if accessor.get("normalized"):
        values /= np.iinfo(dtype).max
    return values


def _primitives(gltf: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for mesh in gltf.get("meshes", []) for p in mesh["primitives"]]


def _stacked_attribute(gltf: dict[str, Any], binary: bytes, name: str) -> np.ndarray | None:
    """One vertex attribute of every primitive, stacked in file order; None
    unless every primitive has it."""
    primitives = _primitives(gltf)
    if not primitives or any(name not in p["attributes"] for p in primitives):
        return None
    return np.vstack([read_accessor(gltf, binary, p["attributes"][name]) for p in primitives])


def _lightmap_uvs(gltf: dict[str, Any], binary: bytes) -> dict[str, np.ndarray | None]:
    """TEXCOORD_1 of every primitive, stacked, with each primitive's triangles."""
    uv = _stacked_attribute(gltf, binary, "TEXCOORD_1")
    if uv is None:
        return {"lightmap_uv": None, "lightmap_faces": None}
    faces, offset = [], 0
    for primitive in _primitives(gltf):
        count = gltf["accessors"][primitive["attributes"]["TEXCOORD_1"]]["count"]
        if "indices" in primitive:
            indices = read_accessor(gltf, binary, primitive["indices"]).reshape(-1, 3)
        else:
            indices = np.arange(count).reshape(-1, 3)
        faces.append(indices + offset)
        offset += count
    return {"lightmap_uv": uv, "lightmap_faces": np.vstack(faces).astype(np.int64)}


def _image_sizes(gltf: dict[str, Any], binary: bytes) -> tuple[tuple[int, int], ...]:
    sizes = []
    for image in gltf.get("images", []):
        view = gltf["bufferViews"][image["bufferView"]] if "bufferView" in image else None
        if view is None:
            continue  # an external image: the format clause reports it
        start = view.get("byteOffset", 0)
        with Image.open(io.BytesIO(binary[start : start + view["byteLength"]])) as img:
            sizes.append(img.size)
    return tuple(sizes)
