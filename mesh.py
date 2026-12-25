"""Geometry: loading, placing, collision and LODs. Everything is Y up, in metres, with the front towards +Z (glTF)."""
import json
import struct
from pathlib import Path

import numpy as np
import trimesh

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


def load(path: Path) -> dict:
    source = trimesh.load(str(path), force="mesh", process=False)
    if not len(source.faces):
        raise ValueError("This mesh has no triangles.")
    points, faces = np.array(source.vertices, float), np.array(source.faces)
    uv = getattr(source.visual, "uv", None)
    normals = np.array(source.vertex_normals) if has_normals(path) else smooth_normals(points, faces)
    return {"points": points, "faces": faces, "normals": normals,
            "uv": np.array(uv, float) if uv is not None and len(uv) == len(points) else None,
            "material": getattr(source.visual, "material", None)}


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
    return {**mesh, "points": (points - origin) * size / current, "normals": mesh["normals"] @ rotation.T}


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
    return {**mesh, "points": points[corners[chosen]], "faces": index.reshape(-1, 3),
            "normals": normals[corners[chosen]], "uv": None if uv is None else uv[chosen]}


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
