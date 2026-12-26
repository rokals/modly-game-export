"""Geometry: loading, placing, collision and LODs. Everything is Y up, in metres, with the front towards +Z (glTF)."""
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

MAX_HULL_VERTICES = 32
LOD_SHARES = (0.5, 0.25, 0.1)


def has_normals(path: Path) -> bool:
    with open(path, "rb") as handle:
        magic, _, _, length, _ = struct.unpack("<4sIIII", handle.read(20))
        if magic != b"glTF":
            raise ValueError("Game Export needs a GLB mesh.")
        data = json.loads(handle.read(length))
    return all("NORMAL" in part["attributes"] for item in data["meshes"] for part in item["primitives"])


def weld(points):
    """Index of the shared position of each vertex: a GLB repeats the vertices along the UV seams."""
    _, first, index = np.unique(np.asarray(points, np.float32), axis=0, return_index=True, return_inverse=True)
    return first, index.ravel()


def smooth_normals(points, faces):
    first, index = weld(points)
    normals = np.array(trimesh.Trimesh(points[first], index[faces], process=False).vertex_normals)
    return normals[index]


def read_skin(path: Path, count: int) -> dict | None:
    """Skeleton and weights of a GLB with a single skinned mesh, as Auto Rig writes it."""
    with open(path, "rb") as handle:
        _, _, _, length, _ = struct.unpack("<4sIIII", handle.read(20))
        data = json.loads(handle.read(length))
        blob = handle.read()[8:]
    if not data.get("skins"):
        return None

    def values(index):
        entry = data["accessors"][index]
        view = data["bufferViews"][entry["bufferView"]]
        kind = np.dtype({5121: "<u1", 5123: "<u2", 5126: "<f4"}[entry["componentType"]])
        width = {"VEC4": 4, "MAT4": 16}[entry["type"]]
        start, step = view.get("byteOffset", 0) + entry.get("byteOffset", 0), view.get("byteStride") or kind.itemsize * width
        rows = np.lib.stride_tricks.as_strided(np.frombuffer(blob, np.uint8)[start:],
                                               (entry["count"], kind.itemsize * width), (step, 1))
        found = np.ascontiguousarray(rows).view(kind).reshape(-1, width)
        return found / np.iinfo(kind).max if entry.get("normalized") else found

    nodes, skin = data["nodes"], data["skins"][0]
    parts = [part["attributes"] for item in data["meshes"] for part in item["primitives"]]
    if any("JOINTS_0" not in part for part in parts):
        raise ValueError("Only a part of this mesh has a skeleton.")
    joints = np.concatenate([values(part["JOINTS_0"]) for part in parts]).astype(np.int64)
    weights = np.concatenate([values(part["WEIGHTS_0"]) for part in parts]).astype(float)
    if len(joints) != count:
        raise ValueError("The skeleton of this mesh cannot be read.")
    # The bind matrices say where the bones are in the space of the vertices.
    if "inverseBindMatrices" not in skin:
        raise ValueError("The skeleton of this mesh has no bind pose.")
    bind = np.linalg.inv(values(skin["inverseBindMatrices"]).astype(float).reshape(-1, 4, 4).transpose(0, 2, 1))
    rank = {joint: number for number, joint in enumerate(skin["joints"])}
    above = {child: index for index, node in enumerate(nodes) for child in node.get("children", [])}

    def parent(joint):
        while joint in above:
            joint = above[joint]
            if joint in rank:
                return rank[joint]
        return -1

    return {"names": [nodes[joint].get("name", f"bone_{number}") for number, joint in enumerate(skin["joints"])],
            "parents": [parent(joint) for joint in skin["joints"]], "positions": bind[:, :3, 3], "joints": joints,
            "axes": bind[:, :3, :3] / np.maximum(np.linalg.norm(bind[:, :3, :3], axis=1, keepdims=True), 1e-12),
            "weights": weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)}


def load(path: Path) -> dict:
    source = trimesh.load(str(path), force="mesh", process=False)
    if not len(source.faces):
        raise ValueError("This mesh has no triangles.")
    points, faces = np.array(source.vertices, float), np.array(source.faces)
    uv = getattr(source.visual, "uv", None)
    normals = np.array(source.vertex_normals) if has_normals(path) else smooth_normals(points, faces)
    return {"points": points, "faces": faces, "normals": normals,
            "uv": np.array(uv, float) if uv is not None and len(uv) == len(points) else None,
            "material": getattr(source.visual, "material", None), "skin": read_skin(path, len(points))}


def place(mesh: dict, size: float, measure: str, turn: int, pivot: str) -> dict:
    angle = np.radians(turn)
    rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    points = mesh["points"] @ rotation.T
    low, high = points.min(axis=0), points.max(axis=0)
    extent = high - low
    origin = (low + high) / 2
    if pivot == "bottom":
        origin[1] = low[1]
    current = extent[1] if measure == "height" else extent.max()
    if current <= 0:
        raise ValueError("This mesh is flat: set Size Is The to Longest side.")
    skin = mesh["skin"]
    if skin:
        skin = {**skin, "positions": (skin["positions"] @ rotation.T - origin) * size / current,
                "axes": rotation @ skin["axes"]}
    return {**mesh, "points": (points - origin) * size / current, "normals": mesh["normals"] @ rotation.T, "skin": skin}


def reduce(mesh: dict, share: float) -> dict:
    """Lighter copy that keeps the UVs, so every LOD uses the same textures."""
    import pymeshlab

    data = {"vertex_matrix": mesh["points"], "face_matrix": mesh["faces"].astype(np.int32)}
    if mesh["uv"] is not None:
        data["v_tex_coords_matrix"] = mesh["uv"]
    work = pymeshlab.MeshSet()
    work.add_mesh(pymeshlab.Mesh(**data))
    if mesh["uv"] is not None:
        work.compute_texcoord_transfer_vertex_to_wedge()
    work.meshing_remove_duplicate_vertices()  # closes the UV seams, the UVs are now on the corners
    options = {"targetfacenum": max(12, int(len(mesh["faces"]) * share)), "preserveboundary": True,
               "preservenormal": True, "qualitythr": 0.3}
    if mesh["uv"] is None:
        work.meshing_decimation_quadric_edge_collapse(**options)
    else:
        work.meshing_decimation_quadric_edge_collapse_with_texture(**options)
    result = work.current_mesh()
    points, faces = result.vertex_matrix(), result.face_matrix()
    normals = np.array(trimesh.Trimesh(points, faces, process=False).vertex_normals)
    corners = faces.ravel()
    uv = result.wedge_tex_coord_matrix() if mesh["uv"] is not None else None
    # Back to one vertex per position and UV.
    key = corners[:, None].astype(float) if uv is None else np.column_stack([corners, uv])
    _, chosen, index = np.unique(key, axis=0, return_index=True, return_inverse=True)
    skin = mesh["skin"]
    if skin:
        nearest = cKDTree(mesh["points"]).query(points)[1][corners[chosen]]
        skin = {**skin, "joints": skin["joints"][nearest], "weights": skin["weights"][nearest]}
    return {**mesh, "points": points[corners[chosen]], "faces": index.reshape(-1, 3),
            "normals": normals[corners[chosen]], "uv": None if uv is None else uv[chosen], "skin": skin}


def hull(points) -> trimesh.Trimesh:
    """Convex hull light enough for a physics engine."""
    full = trimesh.convex.convex_hull(points)
    if len(full.vertices) <= MAX_HULL_VERTICES:
        return full
    # The farthest points along evenly spread directions.
    step = np.arange(MAX_HULL_VERTICES) + 0.5
    height, around = 1 - 2 * step / MAX_HULL_VERTICES, np.pi * (1 + 5 ** 0.5) * step
    ring = np.sqrt(1 - height ** 2)
    directions = np.column_stack([ring * np.cos(around), height, ring * np.sin(around)])
    extent = np.ptp(full.vertices, axis=0)
    chosen = np.unique(np.argmax((full.vertices / np.maximum(extent, 1e-9)) @ directions.T, axis=0))
    return trimesh.convex.convex_hull(full.vertices[chosen])


def collision(mesh: dict, kind: str) -> list:
    """List of convex (points, faces)."""
    points = mesh["points"]
    if kind == "none":
        return []
    if kind == "box":
        low, high = points.min(axis=0), points.max(axis=0)
        shapes = [trimesh.creation.box(high - low, trimesh.transformations.translation_matrix((low + high) / 2))]
    elif kind == "convex":
        shapes = [hull(points)]
    else:
        import coacd

        coacd.set_log_level("error")
        light = reduce({**mesh, "uv": None}, min(1.0, 10000 / len(mesh["faces"])))
        first, index = weld(light["points"])
        parts = coacd.run_coacd(coacd.Mesh(light["points"][first], index[light["faces"]]), threshold=0.08,
                                max_convex_hull=12, preprocess_mode="on", preprocess_resolution=40,
                                mcts_iterations=60, mcts_nodes=12)
        shapes = [hull(np.asarray(part[0])) for part in parts]
    return [(np.asarray(shape.vertices), np.asarray(shape.faces)) for shape in shapes]
