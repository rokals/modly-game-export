import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import textures  # noqa: E402
from mesh import collision, load, place, reduce  # noqa: E402


@pytest.fixture
def source(tmp_path):
    """A textured column, off centre, with a bump on its -Z side (the front of a TRELLIS.2 model)."""
    ball = trimesh.creation.uv_sphere(count=[40, 40])
    points = ball.vertices * (0.3, 1.0, 0.3) + (2, 5, 0)
    points[np.argmin(points[:, 2]), 2] -= 0.5
    uv = np.column_stack([np.arctan2(ball.vertices[:, 0], ball.vertices[:, 1]) / 7 + 0.5, ball.vertices[:, 2] / 2 + 0.5])
    flat = lambda color: Image.new("RGB", (8, 8), color)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=flat((200, 40, 30)), metallicRoughnessTexture=flat((0, 180, 60)),
        normalTexture=flat((128, 200, 255)), metallicFactor=1.0, roughnessFactor=1.0)
    path = tmp_path / "in.glb"
    trimesh.Trimesh(points, ball.faces, visual=trimesh.visual.TextureVisuals(uv, material=material),
                    process=False).export(path)
    return path


def run(source, workspace, **params):
    line = json.dumps({"input": {"filePath": str(source)}, "params": params, "workspaceDir": str(workspace)})
    result = subprocess.run([sys.executable, str(ROOT / "processor.py")], input=line + "\n", capture_output=True,
                            text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    return [json.loads(text) for text in result.stdout.splitlines()]


def test_place(source):
    mesh = place(load(source), 1.2, "height", 180, "bottom")
    low, high = mesh["points"].min(axis=0), mesh["points"].max(axis=0)
    assert np.allclose([low[1], high[1]], [0, 1.2])
    assert np.allclose(low + high, [0, 1.2, 0], atol=1e-6)
    front = mesh["points"][np.argmax(np.abs(mesh["points"][:, 2] - np.median(mesh["points"][:, 2])))]
    assert front[2] > 0  # the bump now looks towards +Z


def test_textures(source):
    material = load(source)["material"]
    unreal, unity = textures.export(material, "unreal"), textures.export(material, "unity")
    assert unreal["ORM"].getpixel((0, 0)) == (255, 180, 60)
    assert unity["MetallicSmoothness"].getpixel((0, 0)) == (60, 60, 60, 75)
    assert unreal["Normal"].getpixel((0, 0)) == (128, 55, 255)
    assert unity["Normal"].getpixel((0, 0)) == (128, 200, 255)


def test_reduce_keeps_uvs(source):
    mesh = load(source)
    light = reduce(mesh, 0.25)
    assert len(light["faces"]) <= len(mesh["faces"]) * 0.3
    _, nearest = trimesh.proximity.ProximityQuery(
        trimesh.Trimesh(mesh["points"], mesh["faces"], process=False)).vertex(light["points"])
    assert np.median(np.abs(light["uv"] - mesh["uv"][nearest])) < 0.05


@pytest.mark.parametrize("kind", ["box", "convex", "parts"])
def test_collision(source, kind):
    shapes = collision(place(load(source), 1.2, "height", 0, "bottom"), kind)
    assert shapes and all(len(points) <= 32 and trimesh.Trimesh(points, faces).is_convex for points, faces in shapes)


def test_every_engine(source, tmp_path):
    messages = run(source, tmp_path, engine="all", name="Lit du héros", size=120)
    assert messages[-1]["type"] == "done", messages[-1]
    exports, name = tmp_path / "Exports", "Lit_du_heros"
    unreal = (exports / "Unreal" / name / f"SM_{name}.fbx").read_bytes()
    assert f"UCX_SM_{name}_01".encode() in unreal
    unity = (exports / "Unity" / "Modly" / name / f"{name}.fbx").read_bytes()
    assert all(f"{name}_{part}".encode() in unity for part in ("LOD0", "LOD1", "LOD2", "Collider_01"))
    assert (exports / "Unity" / "Modly" / "Editor" / "ModlyImport.cs").is_file()
    godot = trimesh.load(exports / "Godot" / name / f"{name}.glb")
    assert any(node.endswith("-convcolonly") for node in godot.graph.nodes_geometry)
    preview = trimesh.load(messages[-1]["result"]["filePath"], force="mesh")
    assert np.isclose(np.ptp(preview.vertices[:, 1]), 1.2) and preview.visual.material.normalTexture is not None


def test_skeleton(source, tmp_path):
    import glb

    mesh = load(source)
    side = (mesh["points"][:, 1] > 5).astype(int)
    mesh["skin"] = {"names": ["root", "tip"], "parents": [-1, 0], "positions": np.array([[2.0, 4, 0], [2, 5, 0]]),
                    "joints": np.column_stack([side, side * 0, side * 0, side * 0]),
                    "weights": np.tile([1.0, 0, 0, 0], (len(side), 1))}
    path = tmp_path / "rigged.glb"
    glb.write(path, "in", mesh)
    placed = place(load(path), 1.2, "height", 180, "bottom")
    assert placed["skin"]["names"] == ["root", "tip"] and placed["skin"]["parents"] == [-1, 0]
    assert np.allclose(placed["skin"]["positions"][:, 1], [0, 0.6], atol=1e-3)
    light = reduce(placed, 0.25)
    assert len(light["skin"]["joints"]) == len(light["points"])
    assert np.mean((light["points"][:, 1] > 0.6) == light["skin"]["joints"][:, 0]) > 0.9

    messages = run(path, tmp_path, engine="all", name="Rig", size=120)
    assert messages[-1]["type"] == "done", messages[-1]
    unreal = (tmp_path / "Exports" / "Unreal" / "Rig" / "SK_Rig.fbx").read_bytes()
    assert b"LimbNode" in unreal and b"Cluster" in unreal and b"UCX_" not in unreal
    again = load(tmp_path / "Exports" / "Godot" / "Rig" / "Rig.glb")
    assert np.allclose(again["skin"]["positions"], placed["skin"]["positions"], atol=1e-5)


def test_eyelids_keep_their_axes(source, tmp_path):
    import glb

    mesh = load(source)
    lid = trimesh.transformations.euler_matrix(0.2, 0.3, 0.1)[:3, :3]
    mesh["skin"] = {"names": ["head", "eyelid_upper_l"], "parents": [-1, 0], "positions": np.array([[2.0, 4, 0], [2, 5, 1]]),
                    "axes": np.array([np.eye(3), lid]), "joints": np.zeros((len(mesh["points"]), 4), int),
                    "weights": np.tile([1.0, 0, 0, 0], (len(mesh["points"]), 1))}
    glb.write(tmp_path / "in.glb", "in", mesh)
    placed = place(load(tmp_path / "in.glb"), 1.2, "height", 180, "bottom")
    half_turn = np.diag([-1.0, 1, -1])
    assert np.allclose(placed["skin"]["axes"], [half_turn, half_turn @ lid], atol=1e-5)
    glb.write(tmp_path / "out.glb", "out", placed)
    again = load(tmp_path / "out.glb")["skin"]
    assert np.allclose(again["axes"][1], half_turn @ lid, atol=1e-5)
    assert np.allclose(again["positions"], placed["skin"]["positions"], atol=1e-5)


def test_missing_mesh(tmp_path):
    assert run(tmp_path / "none.glb", tmp_path)[-1]["type"] == "error"
