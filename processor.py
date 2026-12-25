"""Game Export: a Modly process node.

Protocol: one JSON line on stdin { input, params, workspaceDir }, JSON lines on stdout
{ type: progress | log | done | error }.
"""
import contextlib
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

import glb
import textures
from mesh import LOD_SHARES, collision, load, place, reduce

ENGINES = ("unreal", "unity", "godot")
OUT = sys.stdout


def emit(message: dict):
    print(json.dumps(message), file=OUT, flush=True)


def progress(percent: float, label: str):
    emit({"type": "progress", "percent": round(percent), "label": label})


def clean_name(text: str) -> str:
    plain = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", plain).strip("_") or "Model"


def write_fbx(job: dict):
    """In its own process: the libraries inside Blender clash with those of the other packages."""
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "job.pickle"
        file.write_bytes(pickle.dumps(job))
        result = subprocess.run([sys.executable, str(Path(__file__).with_name("fbx.py")), str(file)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if result.returncode or not job["path"].is_file():
        raise RuntimeError("The FBX export failed: " + (result.stdout.strip().splitlines() or ["no message"])[-1])


def export(engine: str, folder: Path, name: str, mesh: dict, shapes: list, lods: int) -> Path:
    """Writes the files of one engine and returns the folder to drop into the project."""
    if engine == "unity":
        root = folder / "Unity" / "Modly"
        target = root / name
        (root / "Editor").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__).with_name("ModlyImport.cs"), root / "Editor" / "ModlyImport.cs")
    else:
        root = target = folder / engine.capitalize() / name
    target.mkdir(parents=True, exist_ok=True)
    if engine == "godot":
        glb.write(target / f"{name}.glb", name, mesh, shapes)
        return root
    unreal, paths = engine == "unreal", {}
    for suffix, image in textures.export(mesh["material"], engine).items():
        paths[suffix] = target / f"{'T_' if unreal else ''}{name}_{suffix}.png"
        image.save(paths[suffix])
    meshes = [mesh] + [reduce(mesh, share) for share in (() if unreal else LOD_SHARES[:lods])]
    keep = ("points", "faces", "normals", "uv", "skin")
    write_fbx({"path": target / f"{('SK_' if mesh['skin'] else 'SM_') if unreal else ''}{name}.fbx", "name": name, "engine": engine,
               "meshes": [{key: item[key] for key in keep} for item in meshes], "shapes": shapes, "textures": paths})
    return root


def run(data: dict):
    source = (data.get("input") or {}).get("filePath")
    if not source or not Path(source).is_file():
        raise FileNotFoundError(f"Connect a mesh to this node (file not found: {source})")
    params = data.get("params") or {}
    workspace = Path(data.get("workspaceDir") or os.environ["WORKSPACE_DIR"])
    choice, name = params.get("engine", "unreal"), clean_name(params.get("name") or "Model")
    progress(5, "Loading mesh…")
    mesh = place(load(Path(source)), float(params.get("size", 100)) / 100, params.get("measure", "height"),
                 int(params.get("turn", 180)), params.get("pivot", "bottom"))
    if mesh["skin"]:
        # A fixed collision does not follow the bones: engines use a capsule or a physics asset.
        emit({"type": "log", "message": f"Skeleton found, {len(mesh['skin']['names'])} bones: exported without collision"})
        shapes = []
    else:
        progress(15, "Making the collision…")
        shapes = collision(mesh, params.get("collision", "parts"))
    engines = ENGINES if choice == "all" else (choice,)
    for number, engine in enumerate(engines):
        progress(45 + 45 * number / len(engines), f"Exporting for {engine.capitalize()}…")
        folder = export(engine, workspace / "Exports", name, mesh, shapes, int(params.get("lods", 2)))
        emit({"type": "log", "message": f"{engine.capitalize()}: {folder}"})
    width, height, depth = mesh["points"].max(axis=0) - mesh["points"].min(axis=0)
    emit({"type": "log", "message": f"{len(mesh['faces'])} triangles, {width * 100:.0f} x {depth * 100:.0f} x "
                                    f"{height * 100:.0f} cm (height last), {len(shapes)} collision parts"})
    progress(95, "Saving…")
    folder = workspace / "Workflows"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"game-export-{int(time.time() * 1000)}.glb"
    glb.write(output, name, mesh)
    progress(100, "Done")
    emit({"type": "done", "result": {"filePath": str(output)}})


def main():
    try:
        with contextlib.redirect_stdout(sys.stderr):  # Blender prints on stdout, which belongs to the protocol
            run(json.loads(sys.stdin.readline()))
    except Exception as error:
        emit({"type": "error", "message": str(error)})


if __name__ == "__main__":
    main()
